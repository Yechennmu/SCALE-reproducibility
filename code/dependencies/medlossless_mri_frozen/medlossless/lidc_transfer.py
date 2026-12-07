"""Fetch only the frozen LIDC-IDRI pilot locally and verify it again on ingest."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
from pathlib import Path, PurePosixPath
import random
import shutil
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener
from zipfile import BadZipFile, ZipFile
import zlib

from .lidc_split import COLLECTION, DICOM_UID, PATIENT_ID, SEED, csv_bytes, read_csv, verify_split


API = "https://nbia.cancerimagingarchive.net/nbia-api/services/v4"
SAMPLE_SIZES = {"train": 50, "val": 16}
MAX_ATTEMPTS = 3
MANIFEST_FIELDS = (
    "PatientID", "SeriesInstanceUID", "split", "file_count", "total_bytes", "download_seconds",
    "status", "attempts", "error", "archive_bytes", "archive_sha256",
)
SELECTION_FIELDS = ("PatientID", "SeriesInstanceUID", "split", "ImageCount", "FileSize")


def selection(run, sizes=None):
    """Derive the download allowlist without opening any pixels, including on resume."""
    sizes = SAMPLE_SIZES if sizes is None else sizes
    patients = {}
    pools = {split: [] for split in ("train", "val", "test")}
    for row in verify_split(run):
        patient, split = row["PatientID"], row["split"]
        if patient in patients or not PATIENT_ID.fullmatch(patient) or split not in pools:
            raise ValueError(f"invalid/duplicate frozen split row: {patient}, {split}")
        patients[patient] = (split, int(row["n_ct_series"]))
        pools[split].append(patient)
    rng = random.Random(SEED)
    selected = {patient: split for split in ("train", "val")
                for patient in rng.sample(sorted(pools[split]), sizes[split])}
    seen = set()
    rows = []
    for row in read_csv(run / "lidc_series_metadata.csv"):
        patient, uid = row["PatientID"], row["SeriesInstanceUID"]
        if (patient not in patients or row["Collection"] != COLLECTION or row["Modality"] != "CT"
                or not DICOM_UID.fullmatch(uid) or uid in seen or int(row["ImageCount"]) < 1):
            raise ValueError(f"unexpected CT inventory row: {patient}, {uid}")
        seen.add(uid)
        if patient in selected:
            rows.append(dict(PatientID=patient, SeriesInstanceUID=uid, split=selected[patient],
                             ImageCount=int(row["ImageCount"]), FileSize=int(row["FileSize"] or 0)))
    if Counter(row["PatientID"] for row in rows) != {patient: patients[patient][1] for patient in selected}:
        raise ValueError("selected patients' CT series counts do not match the frozen split")
    return sorted(rows, key=lambda row: (row["PatientID"], row["SeriesInstanceUID"]))


def freeze_selection(run, rows):
    """Record and enforce the exact train/val download allowlist."""
    path = run / "download_selection.csv"
    data = csv_bytes(rows, SELECTION_FIELDS)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("download selection differs; refusing to touch pixel data")
    else:
        with path.open("xb") as handle:
            handle.write(data)


def zip_slices(archive, expected):
    """Validate a TCIA image ZIP and the count of uniquely named DICOM files."""
    members = sorted((info for info in archive.infolist()
                      if not info.is_dir() and info.filename != "LICENSE"),
                     key=lambda info: info.filename)
    names = set()
    for info in members:
        path = PurePosixPath(info.filename)
        name = path.name.casefold()
        if (path.is_absolute() or ".." in path.parts or "\\" in info.filename
                or not name.endswith(".dcm") or name in names or info.file_size < 1):
            raise BadZipFile(f"unexpected or duplicate DICOM ZIP member: {info.filename}")
        names.add(name)
    if len(members) != expected:
        raise BadZipFile(f"DICOM file count {len(members)} != ImageCount {expected}")
    return members


def file_sha256(path):
    """Hash an archive without loading the entire file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_bytes(path, payload):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(payload)
    temporary.replace(path)


def _write_json(path, record):
    _atomic_bytes(path, (json.dumps(record, indent=2) + "\n").encode("utf-8"))


def _inspect(path, row):
    with ZipFile(path) as archive:
        files = zip_slices(archive, row["ImageCount"])
        bad_member = archive.testzip()
        if bad_member is not None:
            raise BadZipFile(f"CRC check failed for {bad_member}")
        return dict(file_count=len(files), total_bytes=sum(info.file_size for info in files),
                    archive_bytes=path.stat().st_size, archive_sha256=file_sha256(path))


def _fetch(row, receipts, archives, proxy):
    uid = row["SeriesInstanceUID"]
    receipt = receipts / f"{uid}.json"
    target = archives / f"{uid}.zip"
    partial = target.with_suffix(".zip.part")
    fields = {key: row[key] for key in ("PatientID", "SeriesInstanceUID", "split")}
    record = dict(**fields, attempts=0, download_seconds=0.0, status="pending")
    if receipt.exists():
        record = json.loads(receipt.read_bytes())
        if any(record.get(key) != value for key, value in fields.items()):
            raise ValueError(f"receipt identity mismatch: {uid}")
    if target.exists():
        verified = _inspect(target, row)
        if record.get("archive_sha256", verified["archive_sha256"]) != verified["archive_sha256"]:
            raise ValueError(f"local archive hash mismatch: {uid}")
        record.update(verified, status="ok", error="")
        _write_json(receipt, record)
        return record
    if record["status"] == "ok":
        raise FileNotFoundError(f"previously verified archive is missing: {target}")
    if partial.exists():
        try:
            verified = _inspect(partial, row)
        except (OSError, EOFError, BadZipFile, zlib.error):
            pass
        else:
            partial.rename(target)
            record.update(verified, status="ok", error="")
            _write_json(receipt, record)
            print(f"{uid} recovered completed local archive", flush=True)
            return record
    opener = build_opener(ProxyHandler({"https": proxy}))
    url = f"{API}/getImage?" + urlencode(dict(NewFileNames="Yes", SeriesInstanceUID=uid))
    while record["attempts"] < MAX_ATTEMPTS:
        start = monotonic()
        record.update(attempts=record["attempts"] + 1, status="interrupted",
                      error="download started but did not reach verification")
        _write_json(receipt, record)
        print(f"{uid} starting attempt {record['attempts']}", flush=True)
        try:
            with opener.open(url, timeout=45) as response, partial.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1 << 20)
            verified = _inspect(partial, row)
            partial.rename(target)
            record.update(verified, status="ok", error="")
        except (OSError, EOFError, HTTPException, BadZipFile, zlib.error) as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            partial.unlink(missing_ok=True)
        record["download_seconds"] += monotonic() - start
        _write_json(receipt, record)
        print(f"{uid} {record['status']} attempt {record['attempts']}: {record['error']}", flush=True)
        if record["status"] == "ok":
            return record
        if record["attempts"] < MAX_ATTEMPTS:
            sleep(3 * record["attempts"])
    record["status"] = "failed"
    _write_json(receipt, record)
    return record


def _failed_patients(records):
    return {row["PatientID"] for row in records if row["status"] == "failed"}


def download(run, archives, proxy, workers):
    """Download bounded batches and stop once over 20% of patients have failures."""
    rows = selection(run)
    freeze_selection(run, rows)
    queue = sorted(rows, key=lambda row: row["FileSize"])
    patients = {row["PatientID"] for row in rows}
    receipts = run / "download_receipts"
    receipts.mkdir(exist_ok=True)
    archives.mkdir(parents=True, exist_ok=True)
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(queue), workers):
            if 5 * len(_failed_patients(records)) > len(patients):
                break
            futures = [pool.submit(_fetch, row, receipts, archives, proxy)
                       for row in queue[start:start + workers]]
            records.extend(future.result() for future in futures)
            records.sort(key=lambda row: (row["PatientID"], row["SeriesInstanceUID"]))
            _atomic_bytes(run / "download_manifest.csv", csv_bytes(records, MANIFEST_FIELDS))
    summary = dict(attempted_series=len(records), planned_series=len(rows),
                   series_status=dict(Counter(row["status"] for row in records)),
                   planned_patients=len(patients), failed_patients=sorted(_failed_patients(records)),
                   archive_bytes=sum(row.get("archive_bytes", 0) for row in records))
    _write_json(run / "download_summary.json", summary)
    if 5 * len(summary["failed_patients"]) > len(patients):
        raise RuntimeError(f"{len(summary['failed_patients'])}/{len(patients)} patients failed (>20%); stopping")
    return summary


def ingest(run, archives, data_root):
    """Verify the transferred archives before safely extracting just the allowlisted series."""
    rows = selection(run)
    freeze_selection(run, rows)
    manifest = read_csv(run / "download_manifest.csv")
    if [row["SeriesInstanceUID"] for row in rows] != [row["SeriesInstanceUID"] for row in manifest]:
        raise ValueError("download manifest does not match the complete allowlist")
    if 5 * len(_failed_patients(manifest)) > len({row["PatientID"] for row in rows}):
        raise RuntimeError("download failure threshold exceeded; refusing ingest")
    results = []
    for row, receipt in zip(rows, manifest, strict=True):
        uid = row["SeriesInstanceUID"]
        if any(row[key] != receipt[key] for key in ("PatientID", "split", "SeriesInstanceUID")):
            raise ValueError(f"download receipt identity mismatch: {uid}")
        if receipt["status"] == "failed":
            continue
        if receipt["status"] != "ok" or int(receipt["file_count"]) != row["ImageCount"]:
            raise ValueError(f"download receipt not verified: {uid}")
        archive_path = archives / f"{uid}.zip"
        if (archive_path.stat().st_size != int(receipt["archive_bytes"])
                or file_sha256(archive_path) != receipt["archive_sha256"]):
            raise ValueError(f"transferred archive hash mismatch: {uid}")
        patient_dir = data_root / COLLECTION / row["PatientID"]
        patient_dir.mkdir(parents=True, exist_ok=True)
        target = patient_dir / uid
        with ZipFile(archive_path) as archive:
            members = zip_slices(archive, row["ImageCount"])
            expected = {f"{index:06}.dcm": info for index, info in enumerate(members, start=1)}
            if target.exists():
                if {path.name for path in target.iterdir()} != expected.keys():
                    raise ValueError(f"existing DICOM names/count do not match ZIP: {uid}")
                for name, info in expected.items():
                    with (target / name).open("rb") as handle:
                        checksum = 0
                        for block in iter(lambda: handle.read(1 << 20), b""):
                            checksum = zlib.crc32(block, checksum)
                    if checksum != info.CRC:
                        raise ValueError(f"existing DICOM CRC does not match ZIP: {uid}/{name}")
            else:
                with TemporaryDirectory(dir=patient_dir) as temp:
                    stage = Path(temp) / uid
                    stage.mkdir()
                    for name, info in expected.items():
                        with archive.open(info) as source, (stage / name).open("xb") as output:
                            shutil.copyfileobj(source, output, length=1 << 20)
                    stage.rename(target)
        results.append(dict(PatientID=row["PatientID"], SeriesInstanceUID=uid,
                            file_count=len(members), archive_sha256=receipt["archive_sha256"]))
        _write_json(run / "ingested_series.json", results)
        print(f"verified and extracted {uid}: {len(members)} DICOM files", flush=True)
    return dict(ingested_series=len(results))


def main():
    """Run the metadata-only plan, local download, or server ingress."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "download", "ingest"))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--proxy")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    if args.command == "plan":
        rows = selection(args.run_dir)
        freeze_selection(args.run_dir, rows)
        result = dict(patients=dict(Counter(split for _, split in {(r["PatientID"], r["split"]) for r in rows})),
                      series=len(rows), images=sum(row["ImageCount"] for row in rows),
                      uncompressed_bytes=sum(row["FileSize"] for row in rows))
    elif args.command == "download" and args.archives is not None and args.proxy:
        result = download(args.run_dir, args.archives, args.proxy, args.workers)
    elif args.command == "ingest" and args.archives is not None and args.data_root is not None:
        result = ingest(args.run_dir, args.archives, args.data_root)
    else:
        parser.error("download requires --archives and --proxy; ingest requires --archives and --data-root")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
