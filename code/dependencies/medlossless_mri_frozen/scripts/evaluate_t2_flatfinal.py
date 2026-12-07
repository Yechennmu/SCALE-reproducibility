"""Evaluate T1 or T2 Flat-Final on the 12 frozen MRI validation volumes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

from analyze_flat_ratio import ROOT, validation_ids
from evaluate_mri_flat import BYTE_COMPONENTS


def worker(args):
    import numpy as np
    import torch

    from medlossless import codec_mri_flatfinal as codec
    from medlossless.evaluate_traditional import _decode_slice, _encode_slice

    torch.set_num_threads(1)
    t1 = np.load(args.cache / f"{args.case}_t1.npy", mmap_mode="r", allow_pickle=False)
    self_mask = args.mode == "self-mask"
    target = t1 if self_mask else np.load(args.cache / f"{args.case}_t2.npy", mmap_mode="r", allow_pickle=False)
    t1_sha = codec.pixel_sha256(t1)
    sequence = "T1" if self_mask else "T2"
    modality = sequence.lower()
    if args.action == "encode":
        stream, stats = codec.encode(
            target, 16, args.checkpoint, sequence_id=sequence, references=None if self_mask else (t1,),
            group=0, levels=4, entropy="no-anchor-rice", t2_predict_from_t1=args.mode == "t1",
        )
        stats["container_header_bytes"] = stats["header_bytes"] - stats["mask_bytes"]
        components = {key: stats[key] for key in BYTE_COMPONENTS}
        if sum(components.values()) != len(stream):
            raise RuntimeError(f"{sequence} codestream byte accounting mismatch")
        args.stream.write_bytes(stream)
        return {
            f"{modality}_bpv": stats["bpv"], "bytes": len(stream), "voxels": int(target.size),
            **components, "exceptions": stats["exceptions"], "zero_layers": stats["zero_layers"],
            "encode_seconds": stats["elapsed_seconds"], "t1_source_sha256": t1_sha,
            "stream_sha256": sha256(stream).hexdigest(),
        }

    reference_metrics = {}
    references = None
    if not self_mask:
        references, reference_metrics = reconstruct_t1(t1, t1_sha, codec, _encode_slice, _decode_slice)
    stream = args.stream.read_bytes()
    restored, stats = codec.decode(stream, args.checkpoint, references=references)
    if restored.dtype != target.dtype or not np.array_equal(restored, target):
        raise RuntimeError(f"{sequence} pixel mismatch")
    return dict(
        pixel_equal=True, decode_seconds=stats["elapsed_seconds"],
        source_pixel_sha256=codec.pixel_sha256(target), restored_pixel_sha256=codec.pixel_sha256(restored),
        decoded_stream_sha256=sha256(stream).hexdigest(), **reference_metrics,
    )


def reconstruct_t1(t1, t1_sha, codec, encode_slice, decode_slice):
    import numpy as np

    # Recreate the independently compressed T1 reconstruction used by the T2 decoder.
    t1_payloads = [encode_slice(layer, "jpeg_ls") for layer in t1]
    restored_t1 = np.stack([decode_slice(payload, "jpeg_ls", t1.shape[1:], t1.dtype)
                            for payload in t1_payloads])
    t1_restored_sha = codec.pixel_sha256(restored_t1)
    if t1_restored_sha != t1_sha:
        raise RuntimeError("T1 JPEG-LS reconstruction mismatch")
    return (restored_t1,), dict(
        t1_restored_sha256=t1_restored_sha, t1_stream_sha256=sha256(b"".join(t1_payloads)).hexdigest(),
        t1_bytes=sum(len(payload) for payload in t1_payloads),
    )


def evaluate_case(args, case, reference, directory):
    stream = Path(directory) / f"{args.mode}_{case}.bin"
    command = [
        sys.executable, __file__, "--cache", str(args.cache), "--checkpoint", str(args.checkpoint),
        "--mode", args.mode, "--case", case, "--stream", str(stream),
    ]
    row = dict(case_id=case)
    for action in ("encode", "decode"):
        child = subprocess.run([*command, "--action", action], cwd=ROOT, capture_output=True, text=True)
        if child.returncode:
            raise RuntimeError(f"{case} {action} failed:\n{child.stderr}")
        row.update(json.loads(child.stdout))
    self_mask = args.mode == "self-mask"
    modality = "t1" if self_mask else "t2"
    if (row["source_pixel_sha256"] != reference[f"{modality}_pixel_sha256"]
            or row["source_pixel_sha256"] != row["restored_pixel_sha256"]
            or row["t1_source_sha256"] != reference["t1_pixel_sha256"]
            or row["stream_sha256"] != row["decoded_stream_sha256"]):
        raise RuntimeError(f"{case}: source or stream hash mismatch")
    if not self_mask and (row["t1_restored_sha256"] != row["t1_source_sha256"]
                          or row["t1_stream_sha256"] != reference["t1_stream_sha256"]
                          or row["t1_bytes"] != reference["t1_bytes"]):
        raise RuntimeError(f"{case}: T1 reference hash mismatch")
    row[f"b0_{modality}_bpv"] = reference[f"{modality}_bpv"]
    row[f"b0_{modality}_bytes"] = reference[f"{modality}_bytes"]
    print(f"{args.mode} {case}: {row[f'{modality}_bpv']:.6f} bpv, exact round trip", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("t1", "mask-only", "self-mask"), default="t1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--action", choices=("encode", "decode"), help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--stream", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.cache, args.checkpoint = args.cache.resolve(), args.checkpoint.resolve()
    split = ROOT / "medlossless/split_frozen_mri.csv"
    ids = validation_ids(split, ROOT / "medlossless/mri_train_ids.json")
    if args.action:
        if args.case not in ids or args.stream is None:
            parser.error("worker requires a frozen validation ID and a stream path")
        print(json.dumps(worker(args)))
        return
    if args.output is None or args.jobs < 1:
        parser.error("evaluation requires --output and positive --jobs")

    baseline = json.loads((ROOT / "runs_ab/m0ab_12vol.json").read_text(encoding="utf-8"))
    reference = {row["case_id"]: row for row in baseline["cases"]}
    if set(reference) != set(ids):
        raise ValueError("JPEG-LS and Flat-Final validation cohorts differ")
    with TemporaryDirectory(prefix="t2-flatfinal-") as directory, ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(evaluate_case, args, case, reference[case], directory) for case in ids]
        rows = [future.result() for future in futures]
    modality = "t1" if args.mode == "self-mask" else "t2"
    result = dict(
        mode=args.mode, validation_ids=ids, split_sha256=sha256(split.read_bytes()).hexdigest(),
        checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(),
        mean_component_bpv={key.removesuffix("_bytes"): mean(8 * r[key] / r["voxels"] for r in rows)
                            for key in BYTE_COMPONENTS},
        all_lossless=True, independent_encode_decode_processes=True, test_pixels_read=False, cases=rows,
    )
    result[f"mean_{modality}_bpv"] = mean(row[f"{modality}_bpv"] for row in rows)
    result[f"mean_b0_{modality}_bpv"] = mean(row[f"b0_{modality}_bpv"] for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{args.mode}: {modality.upper()} {result[f'mean_{modality}_bpv']:.6f} bpv", flush=True)


if __name__ == "__main__":
    main()
