"""Finish the frozen CT-3 validation with disjoint encode and decode workers."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import argparse
import sys

WORK = Path(__file__).resolve().parent
ORIGINAL = Path(r"C:\Users\chenye\Documents\Codex\2026-12-02\yo")
sys.path.insert(0, str(ORIGINAL / "work"))

from evaluate_frozen_entropy import encode_pair, independent
from evaluate_external import ARCHIVES, a6, hash_array, jpegxl, load_volume

FROZEN = ORIGINAL / "outputs/masklink-entropy/formal/manifest.json"
LEGACY = ORIGINAL / "work/masklink-entropy/formal/ct"
STATE = WORK / "mosmed-ct3"


def verify_archive(archive, job):
    member = archive.getinfo(job["member"])
    if f"{member.CRC:08x}" != job["crc32"] or member.file_size != job["file_bytes"]:
        raise ValueError(f"Frozen archive member differs for {job['case']}")


def read_proof(job, directory):
    row = a6.read(directory / "proof.json")
    candidate = directory / "candidate.stream"
    baseline = directory / "baseline.stream"
    if (row["job"] != job or row["exact"] is not True
            or candidate.stat().st_size != row["candidate_bytes"]
            or a6.digest(candidate) != row["candidate_sha256"]
            or baseline.stat().st_size != row["baseline_bytes"]):
        raise ValueError(f"Invalid verified proof for {job['case']}")
    if "baseline_sha256" in row and a6.digest(baseline) != row["baseline_sha256"]:
        raise ValueError(f"Invalid E0 stream digest for {job['case']}")
    return row


def run_encode(job, recipe):
    directory = STATE / job["case"]
    with ZipFile(ARCHIVES["ct"]) as archive:
        verify_archive(archive, job)
        source, _ = load_volume(archive, job)
    print(f"Encoding {job['case']} {source.shape}", flush=True)
    start = perf_counter()
    baseline, candidate = encode_pair(source, job, recipe)
    encode_seconds = perf_counter() - start
    a6.atomic_data(directory / "baseline.stream", baseline)
    a6.atomic_data(directory / "candidate.stream", candidate)
    row = dict(job=job, voxels=int(source.size), shape=list(source.shape),
               dtype=source.dtype.str, voxel_sha256=hash_array(source),
               baseline_bytes=len(baseline), candidate_bytes=len(candidate),
               baseline_sha256=a6.digest(directory / "baseline.stream"),
               candidate_sha256=a6.digest(directory / "candidate.stream"),
               pair_encode_seconds=encode_seconds)
    a6.write(directory / "encoded.json", row)
    print(f"Encoded {job['case']} in {encode_seconds:.1f}s", flush=True)
    return row


def run_verify(row):
    job = row["job"]
    directory = STATE / job["case"]
    with ZipFile(ARCHIVES["ct"]) as archive:
        source, _ = load_volume(archive, job)
    if hash_array(source) != row["voxel_sha256"]:
        raise ValueError(f"Source voxel digest differs for {job['case']}")
    jpeg = jpegxl(source)
    verified = independent(job, directory / "baseline.stream", directory / "candidate.stream",
                           row["voxel_sha256"], jpeg)
    if verified["sha256"] != row["candidate_sha256"] or verified["bytes"] != row["candidate_bytes"]:
        raise ValueError(f"E1 stream identity differs for {job['case']}")
    result = {**row, "jpegxl_bytes": jpeg["bytes"], "jpegxl_sha256": jpeg["stream_sha256"],
              "exact": verified["exact"]}
    a6.write(directory / "proof.json", result)
    return result


def load_manifest():
    manifest = a6.read(FROZEN)
    selection = manifest["candidates"]["ct"]
    if selection["mode"] != "E1":
        raise ValueError("Unexpected frozen CT entropy selection")
    jobs = [job for job in manifest["cases"] if job["dataset"] == "ct"]
    if len({job["case"] for job in jobs}) != 45 or len(jobs) != 45:
        raise ValueError("Expected the frozen 45-case CT-3 cohort")
    if any(job["source_group"] != "CT-3" or job["arm"] != "C2" for job in jobs):
        raise ValueError("Unexpected source cohort or preset")
    return jobs, selection


def run(encode_workers, verify_workers):
    jobs, selection = load_manifest()
    complete = {}
    pending_verify, pending_encode = [], []
    with ZipFile(ARCHIVES["ct"]) as archive:
        for job in jobs:
            verify_archive(archive, job)
            case = job["case"]
            directory = STATE / case
            for previous in (directory, LEGACY / case):
                if (previous / "proof.json").is_file():
                    complete[case] = read_proof(job, previous)
                    break
            else:
                if (directory / "encoded.json").is_file():
                    pending_verify.append(a6.read(directory / "encoded.json"))
                else:
                    pending_encode.append(job)
    print(f"Verified {len(complete)}/{len(jobs)} from existing proofs", flush=True)

    initialize = a6.impl.vc.pilot.initialize
    with ProcessPoolExecutor(max_workers=encode_workers, initializer=initialize) as encoders, \
            ProcessPoolExecutor(max_workers=verify_workers, initializer=initialize) as verifiers:
        encodes = [encoders.submit(run_encode, job, selection["recipe"]) for job in pending_encode]
        verifies = [verifiers.submit(run_verify, row) for row in pending_verify]
        for task in as_completed(encodes):
            verifies.append(verifiers.submit(run_verify, task.result()))
        for task in as_completed(verifies):
            row = task.result()
            case = row["job"]["case"]
            complete[case] = read_proof(row["job"], STATE / case)
    if len(complete) != len(jobs):
        raise ValueError("The frozen cohort is incomplete")
    print(f"Verified {len(complete)}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encode-workers", type=int, default=2)
    parser.add_argument("--verify-workers", type=int, default=2)
    args = parser.parse_args()
    run(args.encode_workers, args.verify_workers)
