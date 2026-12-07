"""Benchmark the signed raster anchor on the existing 45-case CT-3 split."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

from run_mosmed import ARCHIVES, LEGACY, STATE, WORK, a6, hash_array, load_manifest
from run_mosmed import load_volume, read_proof, verify_archive
from mosmed_anchor import decode, migrate, np

RESULTS = WORK / "mosmed-raster"


def original(job):
    for root in (STATE, LEGACY):
        directory = root / job["case"]
        if (directory / "proof.json").is_file():
            return directory, read_proof(job, directory)
    return None


def encode(job, base_directory, base_proof):
    case = job["case"]
    directory = RESULTS / case
    original_stream = (base_directory / "candidate.stream").read_bytes()
    with ZipFile(ARCHIVES["ct"]) as archive:
        verify_archive(archive, job)
        source, _ = load_volume(archive, job)
    start = monotonic()
    stream, old_anchors, new_anchors, tail = migrate(source, original_stream)
    signature = a6.digest(base_directory / "candidate.stream")
    if signature != base_proof["candidate_sha256"]:
        raise ValueError(f"Frozen E1 stream changed for {case}")
    record = {
        "case": case, "job": job, "shape": list(source.shape), "dtype": source.dtype.str,
        "voxels": int(source.size), "source_sha256": hash_array(source),
        "raster_bytes": len(stream), "e1_bytes": len(original_stream),
        "e0_bytes": base_proof["baseline_bytes"], "jpegxl_bytes": base_proof["jpegxl_bytes"],
        "e1_sha256": signature, "refinement_sha256": tail,
        "e1_anchor_packet_bytes": old_anchors, "raster_anchor_packet_bytes": new_anchors,
        "migration_seconds": monotonic() - start,
    }
    path = directory / "raster.stream"
    a6.atomic_data(path, stream)
    record["raster_sha256"] = a6.digest(path)
    a6.write(directory / "encoded.json", record)
    print(f"{case} raster encoded, {record['raster_bytes'] - record['e1_bytes']:+,} bytes vs E1", flush=True)
    return record


def verify(record):
    directory = RESULTS / record["case"]
    path = directory / "raster.stream"
    if a6.digest(path) != record["raster_sha256"] or path.stat().st_size != record["raster_bytes"]:
        raise ValueError(f"Raster stream changed for {record['case']}")
    start = monotonic()
    rebuilt = decode(path.read_bytes(), record["refinement_sha256"])
    with ZipFile(ARCHIVES["ct"]) as archive:
        source, _ = load_volume(archive, record["job"])
    if (list(rebuilt.shape) != record["shape"] or rebuilt.dtype.str != record["dtype"]
            or hash_array(source) != record["source_sha256"] or not np.array_equal(rebuilt, source)):
        raise ValueError(f"Lossless full-volume reconstruction failed for {record['case']}")
    proof = {**record, "exact": True, "verify_seconds": monotonic() - start}
    a6.write(directory / "proof.json", proof)
    print(f"{record['case']} exact after independent full-volume decode", flush=True)
    return proof


def read_existing(job):
    directory = RESULTS / job["case"]
    for name in ("proof.json", "encoded.json"):
        manifest = directory / name
        if manifest.is_file():
            proof = a6.read(manifest)
            path = directory / "raster.stream"
            if proof["job"] != job or a6.digest(path) != proof["raster_sha256"]:
                raise ValueError(f"Existing raster result differs for {job['case']}")
            return proof
    return None


def run(encode_workers, decode_workers, only):
    jobs, _ = load_manifest()
    pending = {job["case"]: job for job in jobs if only is None or job["case"] in only}
    if not pending or (only is not None and set(pending) != set(only)):
        raise ValueError("Unknown case selection")
    target = len(pending)
    count = 0
    todo = {}
    last_progress = monotonic()
    initializer = a6.impl.vc.pilot.initialize
    with ProcessPoolExecutor(max_workers=encode_workers) as encoders, \
            ProcessPoolExecutor(max_workers=decode_workers, initializer=initializer) as verifiers:
        while pending or todo:
            for case, job in list(pending.items()):
                if len(todo) >= encode_workers + decode_workers + 2:
                    break
                record = read_existing(job)
                if record is not None:
                    del pending[case]
                    if record.get("exact"):
                        count += 1
                    else:
                        todo[verifiers.submit(verify, record)] = "verify"
                    continue
                base = original(job)
                if base is not None:
                    del pending[case]
                    todo[encoders.submit(encode, job, *base)] = "encode"
            if not todo and not pending:
                break
            completed = wait(todo, timeout=10, return_when=FIRST_COMPLETED).done
            for task in completed:
                stage = todo.pop(task)
                record = task.result()
                if stage == "encode":
                    todo[verifiers.submit(verify, record)] = "verify"
                else:
                    count += 1
                    print(f"Raster verified {count}/{target}", flush=True)
                last_progress = monotonic()
            if not todo and pending and monotonic() - last_progress > 900:
                raise RuntimeError("No completed baseline streams have appeared for 15 minutes")
            if not todo and pending:
                wait_for_baseline()
    if count != target:
        raise ValueError("Raster cohort is incomplete")
    print(f"Raster verified {count}/{target}", flush=True)


def wait_for_baseline():
    from time import sleep
    sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encode-workers", type=int, default=2)
    parser.add_argument("--decode-workers", type=int, default=2)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    run(args.encode_workers, args.decode_workers, args.only)
