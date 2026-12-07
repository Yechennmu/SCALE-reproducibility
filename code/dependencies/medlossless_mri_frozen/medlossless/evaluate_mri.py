"""Independent-process 12-case MRI evaluation for P2-MRI checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .codec_mri import decode, encode, pixel_sha256


SEQUENCES = ("t1", "t2", "flair")


def _decode_worker(args) -> None:
    stream = Path(args.stream).read_bytes()
    references = None
    if args.ref_t1 and args.ref_t2:
        references = (
            np.load(args.ref_t1, mmap_mode="r", allow_pickle=False),
            np.load(args.ref_t2, mmap_mode="r", allow_pickle=False),
        )
    start = time.perf_counter()
    restored, stats = decode(stream, args.model, references=references)
    elapsed = time.perf_counter() - start
    original = np.load(args.original, mmap_mode="r", allow_pickle=False)
    if not np.array_equal(restored, original):
        raise SystemExit("decoded pixels differ from source")
    print(json.dumps({"decode_seconds": elapsed, "pixel_sha256": pixel_sha256(restored), "stats": stats}, sort_keys=True))


def _run_decode(stream_path: Path, model: Path, original: Path, references: tuple[Path, Path] | None) -> dict:
    command = [sys.executable, "-m", "medlossless.evaluate_mri", "--worker", "--stream", str(stream_path), "--model", str(model), "--original", str(original)]
    if references is not None:
        command.extend(("--ref-t1", str(references[0]), "--ref-t2", str(references[1])))
    result = subprocess.run(command, cwd=Path(__file__).parent.parent, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def evaluate(args) -> dict:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ids = json.loads(Path(args.ids_json).read_text(encoding="utf-8"))["val_ids"][:12]
    cache_dir = Path(args.cache_dir)
    checkpoints = {
        "m0": Path(args.m0),
        "m1": Path(args.m1),
        "m2": Path(args.m2),
    }
    if args.m3:
        checkpoints["m3"] = Path(args.m3)
    rows = []
    decode_times = {variant: [] for variant in checkpoints}
    for case_id in ids:
        arrays = {sequence: cache_dir / f"{case_id}_{sequence}.npy" for sequence in SEQUENCES}
        loaded = {sequence: np.load(path, mmap_mode="r", allow_pickle=False) for sequence, path in arrays.items()}
        voxels = int(np.prod(loaded["flair"].shape, dtype=np.int64))
        t1_stream, t1_stats = encode(loaded["t1"], 16, checkpoints["m0"], sequence_id="T1")
        t2_stream, t2_stats = encode(loaded["t2"], 16, checkpoints["m0"], sequence_id="T2")
        shared = {}
        for sequence, stream, stats in (("t1", t1_stream, t1_stats), ("t2", t2_stream, t2_stats)):
            stream_path = run_dir / f"{case_id}_{sequence}.bin"
            stream_path.write_bytes(stream)
            repeat, _ = encode(loaded[sequence], 16, checkpoints["m0"], sequence_id=sequence.upper())
            if hashlib.sha256(stream).hexdigest() != hashlib.sha256(repeat).hexdigest():
                raise RuntimeError(f"repeat encoding hash mismatch for {case_id} {sequence}")
            decoded = _run_decode(stream_path, checkpoints["m0"], arrays[sequence], None)
            decode_times["m0"].append(decoded["decode_seconds"])
            shared[sequence] = {"bpv": 8 * len(stream) / voxels, "bytes": len(stream), "encode_seconds": stats["elapsed_seconds"], "decode_seconds": decoded["decode_seconds"], "pixel_sha256": decoded["pixel_sha256"]}
        row = {"case_id": case_id, "t1_bpv": shared["t1"]["bpv"], "t2_bpv": shared["t2"]["bpv"]}
        for variant, checkpoint in checkpoints.items():
            references = None if variant == "m0" else (loaded["t1"], loaded["t2"])
            stream, stats = encode(loaded["flair"], 16, checkpoint, sequence_id="FLAIR", references=references)
            stream_path = run_dir / f"{case_id}_{variant}_flair.bin"
            stream_path.write_bytes(stream)
            repeat, _ = encode(loaded["flair"], 16, checkpoint, sequence_id="FLAIR", references=references)
            if hashlib.sha256(stream).hexdigest() != hashlib.sha256(repeat).hexdigest():
                raise RuntimeError(f"repeat encoding hash mismatch for {case_id} {variant} FLAIR")
            decoded = _run_decode(stream_path, checkpoint, arrays["flair"], None if variant == "m0" else (arrays["t1"], arrays["t2"]))
            decode_times[variant].append(decoded["decode_seconds"])
            row[f"{variant}_flair_bpv"] = 8 * len(stream) / voxels
            row[f"{variant}_total_bpv"] = row["t1_bpv"] + row["t2_bpv"] + row[f"{variant}_flair_bpv"]
            row[f"{variant}_flair_encode_seconds"] = stats["elapsed_seconds"]
            row[f"{variant}_flair_decode_seconds"] = decoded["decode_seconds"]
            row[f"{variant}_flair_sha256"] = decoded["pixel_sha256"]
        for left, right in (("m1", "m0"), ("m2", "m1"), ("m3", "m2")):
            if left in checkpoints and right in checkpoints:
                row[f"{left}_minus_{right}_flair_bpv"] = row[f"{left}_flair_bpv"] - row[f"{right}_flair_bpv"]
        rows.append(row)
    summary = {
        "cases": rows,
        "mean_flair_bpv": {variant: float(np.mean([row[f"{variant}_flair_bpv"] for row in rows])) for variant in checkpoints},
        "mean_total_bpv": {variant: float(np.mean([row[f"{variant}_total_bpv"] for row in rows])) for variant in checkpoints},
        "decode_p50_seconds": {variant: float(np.percentile(values, 50)) for variant, values in decode_times.items()},
        "decode_seconds": decode_times,
    }
    (run_dir / "evaluation_12.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--stream", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--ref-t1", type=Path)
    parser.add_argument("--ref-t2", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--ids-json", type=Path)
    parser.add_argument("--m0", type=Path)
    parser.add_argument("--m1", type=Path)
    parser.add_argument("--m2", type=Path)
    parser.add_argument("--m3", type=Path)
    args = parser.parse_args()
    if args.worker:
        _decode_worker(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
