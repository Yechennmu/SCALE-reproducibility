"""Independently encode and decode the frozen 12-case FLAIR cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from analyze_flat_ratio import ROOT, validation_ids


BYTE_COMPONENTS = (
    "anchor_bytes", "coarse_bytes", "flag_bytes", "exception_bytes", "rice_bytes", "rans_bytes",
    "mask_bytes", "zero_layer_bytes", "phase_frame_bytes", "container_header_bytes",
)


def worker(args):
    import numpy as np
    import torch

    from medlossless import codec_mri_flat as flat, codec_mri_flatfinal as final
    from medlossless.bitstream_mri import ZERO_LAYER, parse_container

    codec = final if args.flat_final else flat

    torch.set_num_threads(1)
    flair, t1, t2 = (
        np.load(args.cache_dir / f"{args.case}_{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ("flair", "t1", "t2")
    )
    refs = (t1, t2)
    if args.action == "encode":
        options = {"group": args.group, "levels": args.levels, "entropy": args.entropy} if args.flat_final else {"use_mask": args.use_mask}
        if args.direct_flair:
            options["direct_flair"] = True
        if args.flair_ablation:
            options["flair_ablation"] = args.flair_ablation
        stream, stats = codec.encode(flair, 16, args.checkpoint, references=refs, **options)
        stats["container_header_bytes"] = stats["header_bytes"] - stats["mask_bytes"]
        components = {key: stats.get(key, 0) for key in BYTE_COMPONENTS}
        if sum(components.values()) != len(stream):
            raise RuntimeError(f"{args.case}: codestream byte accounting mismatch")
        meta, offsets, _ = parse_container(stream)
        anchor_indices = list(range(0, len(flair), meta["group"])) if meta["group"] else []
        coded_anchors = sum(codec_id != ZERO_LAYER for codec_id in meta["anchor_codec_ids"])
        args.stream.write_bytes(stream)
        return dict(
            flair_bpv=stats["bpv"], bytes=len(stream), voxels=int(flair.size),
            anchor_layer_indices=anchor_indices, independently_coded_anchor_layers=coded_anchors,
            layer_bytes=[end - start for start, end in zip(offsets, offsets[1:])],
            **components, exceptions=stats["exceptions"], zero_layers=stats["zero_layers"],
            encode_seconds=stats["elapsed_seconds"], stream_sha256=hashlib.sha256(stream).hexdigest(),
        )

    stream = args.stream.read_bytes()
    restored, stats = codec.decode(stream, args.checkpoint, references=refs)
    if restored.dtype != flair.dtype or not np.array_equal(restored, flair):
        raise RuntimeError(f"{args.case}: FLAIR pixel mismatch")
    return dict(
        pixel_equal=True, decode_seconds=stats["elapsed_seconds"],
        source_pixel_sha256=codec.pixel_sha256(flair), restored_pixel_sha256=codec.pixel_sha256(restored),
        decoded_stream_sha256=hashlib.sha256(stream).hexdigest(),
    )


def evaluate_case(args, case_id, baseline, directory):
    stream = Path(directory) / f"{case_id}.bin"
    row = {"case_id": case_id}
    command = [
        sys.executable, str(Path(__file__).resolve()), "--cache-dir", str(args.cache_dir),
        "--checkpoint", str(args.checkpoint), "--case", case_id, "--stream", str(stream),
    ]
    if args.use_mask:
        command.append("--use-mask")
    if args.flat_final:
        command.extend(("--flat-final", "--group", str(args.group), "--levels", str(args.levels), "--entropy", args.entropy))
    if args.direct_flair:
        command.append("--direct-flair")
    if args.flair_ablation:
        command.extend(("--flair-ablation", args.flair_ablation))
    for action in ("encode", "decode"):
        child = subprocess.run([*command, "--action", action], cwd=ROOT, capture_output=True, text=True)
        if child.returncode:
            raise RuntimeError(f"{case_id} {action} failed:\n{child.stderr}")
        row.update(json.loads(child.stdout))
    if (row["source_pixel_sha256"] != baseline["flair_pixel_sha256"]
            or row["source_pixel_sha256"] != row["restored_pixel_sha256"]
            or row["stream_sha256"] != row["decoded_stream_sha256"]):
        raise RuntimeError(f"{case_id}: baseline, restoration or stream hash mismatch")
    row["b0_flair_bpv"] = baseline["flair_bpv"]
    print(f"{case_id}: {row['flair_bpv']:.6f} bpv, exact round trip", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--frozen-m2", action="store_true", help="use the frozen M2 settings and pinned checkpoint")
    parser.add_argument("--flat-final", action="store_true", help="use the zero-flag MED codec")
    parser.add_argument("--group", type=int, help="fixed anchor interval for --flat-final")
    parser.add_argument("--levels", type=int, help="pyramid levels for --flat-final")
    parser.add_argument("--entropy", choices=("rice", "scaled-rice", "ggd-rans", "no-anchor-rice"))
    parser.add_argument("--direct-flair", action="store_true", help="encode FLAIR residuals without flat splitting")
    parser.add_argument("--flair-ablation", choices=("no-mask", "single-scale"))
    parser.add_argument("--use-mask", action="store_true", help="encode with the shared T1 brain mask")
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--stream", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--action", choices=("encode", "decode"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frozen_m2:
        if (args.checkpoint is not None or args.group is not None or args.levels is not None
                or args.entropy is not None):
            parser.error("--frozen-m2 supplies the checkpoint, group, levels and entropy settings")
        args.flat_final = True
        args.group = 0
        args.levels = 4
        args.entropy = "no-anchor-rice"
        args.checkpoint = ROOT / "runs_flat/frozen_m2/m2flat_best.pt"
    else:
        args.group = 8 if args.group is None else args.group
        args.levels = 3 if args.levels is None else args.levels
        args.entropy = args.entropy or "rice"
    if args.checkpoint is None:
        parser.error("--checkpoint is required unless using --frozen-m2")
    if args.group < 0 or (args.group != 8 and not args.flat_final):
        parser.error("--group requires --flat-final and a nonnegative interval")
    if (args.group == 0) != (args.entropy == "no-anchor-rice"):
        parser.error("--group 0 and --entropy no-anchor-rice must be used together")
    if (args.direct_flair or args.flair_ablation) and (not args.flat_final or args.entropy != "no-anchor-rice"):
        parser.error("--flair-ablation requires the anchor-free Flat-Final evaluator")
    if args.entropy != "rice" and not args.flat_final:
        parser.error("--entropy requires --flat-final")
    args.cache_dir = args.cache_dir.resolve()
    args.checkpoint = args.checkpoint.resolve()

    ids = validation_ids(ROOT / "medlossless/split_frozen_mri.csv", ROOT / "medlossless/mri_train_ids.json")
    if args.action:
        if args.case not in ids or args.stream is None:
            parser.error("worker requires a frozen validation ID and a stream path")
        print(json.dumps(worker(args)))
        return
    if args.output is None or args.jobs < 1:
        parser.error("evaluation requires --output and positive --jobs")

    baseline = json.loads((ROOT / "runs_ab/m0ab_12vol.json").read_text(encoding="utf-8"))
    reference = {item["case_id"]: item for item in baseline["cases"]}
    if set(reference) != set(ids):
        raise ValueError("B0 and frozen FLAIR validation cohorts differ")
    with TemporaryDirectory(prefix="mri-flat-") as directory, ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(evaluate_case, args, case, reference[case], directory) for case in ids]
        cases = [future.result() for future in futures]
    bpv = sum(case["flair_bpv"] for case in cases) / len(cases)
    components_bpv = {
        key.removesuffix("_bytes"): sum(8 * case[key] / case["voxels"] for case in cases) / len(cases)
        for key in BYTE_COMPONENTS
    }
    result = dict(
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        test_pixels_read=False, independent_encode_decode_processes=True, all_lossless=True,
        use_mask=args.flair_ablation != "no-mask" and (args.use_mask or args.flat_final), flat_final=args.flat_final, group=args.group, mean_flair_bpv=bpv, mean_flag_bpv=components_bpv["flag"],
        mean_component_bpv=components_bpv, b0_mean_flair_bpv=baseline["mean_flair_bpv"],
        entropy=args.entropy, levels=args.levels, validation_case_ids=ids, cases=cases,
    )
    if args.direct_flair:
        result["direct_flair"] = True
    if args.flair_ablation:
        result["flair_ablation"] = args.flair_ablation
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"FLAIR {bpv:.6f} bpv, flags {components_bpv['flag']:.6f} bpv", flush=True)


if __name__ == "__main__":
    main()
