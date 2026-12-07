"""P1-diag diagnostics for G0, C0, and C1 on the frozen validation cache."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch

from .bitstream import parse_container as parse_g0_container, read_frame as read_g0_frame
from .bitstream_p1 import parse_container as parse_p1_container, read_frame as read_p1_frame, FRAME as P1_FRAME
from .codec_g0 import _context as g0_context, _stages, default_coder as g0_coder
from .codec_learned import _fine_to_coarse, build_features, checkpoint_sha256, load_checkpoint
from .entropy import GaussianRans
from .polyphase import level_shapes
from .predictor import median_prediction, pairwise_variation, residuals

METHODS = ("g0", "c0", "c1")
STAGE_NAMES = ("L1A", "L1B", "L2A", "L2B", "L3A", "L3B")
CHANNEL_NAMES = (
    "prediction_norm", "neighbor_centered_0", "neighbor_centered_1", "neighbor_centered_2", "neighbor_centered_3",
    "neighbor_valid_0", "neighbor_valid_1", "neighbor_valid_2", "neighbor_valid_3", "reference_delta_norm",
)


def read_rows(path, split=None):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if split is None or row["split"] == split]


def rank_values(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return values
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def spearman(first, second):
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    mask = np.isfinite(first) & np.isfinite(second)
    if np.count_nonzero(mask) < 2:
        return None
    a, b = rank_values(first[mask]), rank_values(second[mask])
    a -= a.mean()
    b -= b.mean()
    denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def escape_count(coder, symbols, indexes):
    symbols = np.asarray(symbols, dtype=np.int64).reshape(-1)
    indexes = np.asarray(indexes, dtype=np.int64).reshape(-1)
    _, lengths, offsets = coder.cdf_arguments
    maximum = np.asarray(lengths, dtype=np.int64)[indexes] - 2
    value = symbols - np.asarray(offsets, dtype=np.int64)[indexes]
    return int(np.count_nonzero((value < 0) | (value >= maximum)))


def update_stats(stats, method, stage_name, target, symbols, indexes, sigma, mean_q, features, coder, region_mask):
    target = np.asarray(target, dtype=np.int64).reshape(-1)
    residual = np.asarray(target, dtype=np.int64) - 0
    symbols = np.asarray(symbols, dtype=np.int64).reshape(-1)
    indexes = np.asarray(indexes, dtype=np.int64).reshape(-1)
    payload = coder.encode(symbols.astype(np.int32), indexes)
    bypass = int(coder.bypass_bits(symbols, indexes))
    escapes = escape_count(coder, symbols, indexes)
    entry = stats[method]["stages"][stage_name]
    entry["symbols"] += int(symbols.size)
    entry["payload_bytes"] += len(payload)
    entry["frame_bytes"] += P1_FRAME.size + len(payload)
    entry["bypass_bits"] += bypass
    entry["escape_symbols"] += escapes
    entry["abs_symbol_sum"] += float(np.abs(symbols).sum())
    entry["abs_residual_sum"] += float(np.abs(residual).sum())
    entry["index_hist"] += Counter(indexes.tolist())
    stats[method]["total_symbols"] += int(symbols.size)
    sample_count = min(64, symbols.size)
    if sample_count:
        sample_positions = np.linspace(0, symbols.size - 1, sample_count, dtype=np.int64)
        stats[method]["all_symbols"].append(symbols[sample_positions].astype(np.int64, copy=True))
        stats[method]["all_indexes"].append(indexes[sample_positions].astype(np.int64, copy=True))
        stats[method]["all_sigmas"].append(np.asarray(sigma, dtype=np.float64).reshape(-1)[sample_positions].copy())
        stats[method]["all_abs_residual"].append(np.abs(residual[sample_positions]).copy())
        stats[method]["all_abs_symbol"].append(np.abs(symbols[sample_positions]).copy())
        stats[method]["all_mean_q"].append(np.asarray(mean_q, dtype=np.int64).reshape(-1)[sample_positions].copy())
        stats[method]["feature_values"].append(np.asarray(features, dtype=np.float32)[sample_positions].copy())
    if region_mask is not None:
        region_mask = np.asarray(region_mask, dtype=bool).reshape(-1)
        for region_name, mask in (("min_value", region_mask), ("non_min", ~region_mask)):
            if not np.any(mask):
                continue
            region = stats[method]["regions"][region_name]
            region["symbols"] += int(np.count_nonzero(mask))
            region["abs_symbol_sum"] += float(np.abs(symbols[mask]).sum())
            region["abs_residual_sum"] += float(np.abs(residual[mask]).sum())
            region["isolated_payload_bytes"] += len(coder.encode(symbols[mask].astype(np.int32), indexes[mask]))
            region["bypass_bits"] += int(coder.bypass_bits(symbols[mask], indexes[mask]))


def empty_method_stats():
    return {
        "header_bytes": 0, "anchor_bytes": 0, "coarse_bytes": 0,
        "stages": {name: {"symbols": 0, "payload_bytes": 0, "frame_bytes": 0, "bypass_bits": 0,
                           "escape_symbols": 0, "abs_symbol_sum": 0.0, "abs_residual_sum": 0.0,
                           "index_hist": Counter()} for name in STAGE_NAMES},
        "total_symbols": 0, "all_symbols": [], "all_indexes": [], "all_sigmas": [], "all_abs_residual": [],
        "all_abs_symbol": [], "all_mean_q": [], "feature_values": [],
        "regions": {"min_value": {"symbols": 0, "abs_symbol_sum": 0.0, "abs_residual_sum": 0.0,
                                    "isolated_payload_bytes": 0, "bypass_bits": 0},
                     "non_min": {"symbols": 0, "abs_symbol_sum": 0.0, "abs_residual_sum": 0.0,
                                  "isolated_payload_bytes": 0, "bypass_bits": 0}},
    }


def model_predict(model, features):
    chunks = []
    scales = []
    device = next(model.parameters()).device
    with torch.inference_mode():
        for begin in range(0, len(features), 65536):
            tensor = torch.from_numpy(features[begin:begin + 65536]).to(device)
            mean, scale = model(tensor)
            chunks.append(mean.cpu().numpy())
            scales.append(scale.cpu().numpy())
    return np.concatenate(chunks), np.concatenate(scales)


def g0_phase_items(image, levels=3):
    levels_data = _fine_to_coarse(image, levels)
    shapes = level_shapes(image.shape, levels)
    coder = g0_coder()
    for level, shape, stage, positions in _stages(shapes):
        if stage == "A":
            work = np.empty(shape, dtype=image.dtype)
            work[::2, ::2] = levels_data[level + 1]
        prediction, indexes = g0_context(work, positions, stage, 1.0, coder)
        target = levels_data[level][positions[:, 0], positions[:, 1]]
        symbols = residuals(target, prediction)
        values, valid = __import__("medlossless.polyphase", fromlist=["neighbors"]).neighbors(work, positions, stage)
        magnitude, pairs = pairwise_variation(values, valid)
        sigma = np.maximum(0.5, np.divide(magnitude, pairs))
        features = np.zeros((len(symbols), len(CHANNEL_NAMES)), dtype=np.float32)
        mean_q = np.zeros(len(symbols), dtype=np.int64)
        region_mask = target == int(np.asarray(image).min())
        yield level, stage, positions, target, symbols, indexes, sigma, mean_q, features, region_mask, coder
        work[positions[:, 0], positions[:, 1]] = target


def learned_phase_items(image, model, levels=3):
    levels_data = _fine_to_coarse(image, levels)
    previous = None
    if model.variant == "c1":
        raise ValueError("C1 phase analysis requires previous image")
    shapes = level_shapes(image.shape, levels)
    coder = g0_coder()
    for level, shape, stage, positions in _stages(shapes):
        if stage == "A":
            work = np.empty(shape, dtype=image.dtype)
            work[::2, ::2] = levels_data[level + 1]
        values, valid = __import__("medlossless.polyphase", fromlist=["neighbors"]).neighbors(work, positions, stage)
        prediction = median_prediction(values, valid)
        features = build_features(values, valid, prediction, None, "c0", model.value_scale)
        mean_float, scale_float = model_predict(model, features)
        mean_q = np.floor(mean_float.astype(np.float64) + 0.5).astype(np.int64)
        indexes = coder.build_indexes(scale_float)
        target = levels_data[level][positions[:, 0], positions[:, 1]]
        symbols = residuals(target, prediction).astype(np.int64) - mean_q
        region_mask = target == int(np.asarray(image).min())
        yield level, stage, positions, target, symbols, indexes, scale_float, mean_q, features, region_mask, coder
        work[positions[:, 0], positions[:, 1]] = target


def analyze_case(image, model_path=None, method="g0", previous=None):
    stats = empty_method_stats()
    if method == "g0":
        for level, stage, positions, target, symbols, indexes, sigma, mean_q, features, region_mask, coder in g0_phase_items(image):
            update_stats({method: stats}, method, f"L{level + 1}{stage}", target, symbols, indexes, sigma, mean_q, features, coder, region_mask)
        return stats
    model, _ = load_checkpoint(str(model_path))
    return analyze_learned_case(image, model, previous, stats, method)

def merge_method_stats(destination, source, method):
    for key in ("header_bytes", "anchor_bytes", "coarse_bytes"):
        destination[key] += source[method][key]
    for stage_name in STAGE_NAMES:
        target = destination["stages"][stage_name]
        source_stage = source[method]["stages"][stage_name]
        for key in ("symbols", "payload_bytes", "frame_bytes", "bypass_bits", "escape_symbols", "abs_symbol_sum", "abs_residual_sum"):
            target[key] += source_stage[key]
        target["index_hist"].update(source_stage["index_hist"])
    destination["total_symbols"] += source[method]["total_symbols"]
    for key in ("all_symbols", "all_indexes", "all_sigmas", "all_abs_residual", "all_abs_symbol", "all_mean_q"):
        destination[key].extend(source[method][key])
    destination["feature_values"].extend(source[method]["feature_values"])
    for region_name, region in source[method]["regions"].items():
        for key in ("symbols", "abs_symbol_sum", "abs_residual_sum", "isolated_payload_bytes", "bypass_bits"):
            destination["regions"][region_name][key] += region[key]

def analyze_learned_case(volume, model, previous, stats, method):
    levels_data = _fine_to_coarse(volume, 3)
    previous_data = None if previous is None else _fine_to_coarse(previous, 3)
    coder = g0_coder()
    shapes = level_shapes(volume.shape, 3)
    for level, shape, stage, positions in _stages(shapes):
        if stage == "A":
            work = np.empty(shape, dtype=volume.dtype)
            work[::2, ::2] = levels_data[level + 1]
        values, valid = __import__("medlossless.polyphase", fromlist=["neighbors"]).neighbors(work, positions, stage)
        prediction = median_prediction(values, valid)
        reference = None if model.variant == "c0" else previous_data[level]
        features = build_features(values, valid, prediction, None if reference is None else reference[positions[:, 0], positions[:, 1]], model.variant, model.value_scale)
        mean_float, scale_float = model_predict(model, features)
        mean_q = np.floor(mean_float.astype(np.float64) + 0.5).astype(np.int64)
        indexes = coder.build_indexes(scale_float)
        target = levels_data[level][positions[:, 0], positions[:, 1]]
        symbols = residuals(target, prediction).astype(np.int64) - mean_q
        region_mask = target == int(np.asarray(volume).min())
        update_stats({method: stats}, method, f"L{level + 1}{stage}", target, symbols, indexes, scale_float, mean_q, features, coder, region_mask)
        work[positions[:, 0], positions[:, 1]] = target
    return stats


def frame_bytes(data, p1=False):
    if p1:
        meta, offsets, stream = parse_p1_container(data)
        reader = read_p1_frame
    else:
        meta, offsets, stream = parse_g0_container(data)
        reader = read_g0_frame
    per_layer = []
    for begin, end in zip(offsets, offsets[1:]):
        cursor = begin
        frames = []
        while cursor < end:
            payload, cursor = reader(stream, cursor, end)
            frames.append(P1_FRAME.size + len(payload))
        per_layer.append(frames)
    return meta, offsets, per_layer


def finalize_stats(stats):
    result = {}
    for method, value in stats.items():
        stages = {}
        for name, entry in value["stages"].items():
            hist = {str(index): int(count) for index, count in sorted(entry["index_hist"].items())}
            stages[name] = {key: val for key, val in entry.items() if key != "index_hist"}
            stages[name]["index_hist"] = hist
            stages[name]["bypass_bytes_equiv"] = (entry["bypass_bits"] + 7) // 8
            stages[name]["escape_rate"] = entry["escape_symbols"] / entry["symbols"] if entry["symbols"] else 0.0
        all_sigma = np.concatenate(value["all_sigmas"]) if value["all_sigmas"] else np.empty(0, dtype=np.float64)
        all_abs_r = np.concatenate(value["all_abs_residual"]) if value["all_abs_residual"] else np.empty(0, dtype=np.float64)
        all_abs_s = np.concatenate(value["all_abs_symbol"]) if value["all_abs_symbol"] else np.empty(0, dtype=np.float64)
        all_mu = np.concatenate(value["all_mean_q"]) if value["all_mean_q"] else np.empty(0, dtype=np.int64)
        indexes = np.concatenate(value["all_indexes"]) if value["all_indexes"] else np.empty(0, dtype=np.int64)
        features = np.concatenate(value["feature_values"], axis=0) if value["feature_values"] else np.empty((0, len(CHANNEL_NAMES)))
        input_stats = {}
        for column, name in enumerate(CHANNEL_NAMES):
            data = features[:, column] if features.size else np.empty(0)
            input_stats[name] = {"mean": float(data.mean()) if data.size else 0.0, "std": float(data.std()) if data.size else 0.0,
                                 "min": float(data.min()) if data.size else 0.0, "max": float(data.max()) if data.size else 0.0}
        result[method] = {
            "header_bytes": value["header_bytes"], "anchor_bytes": value["anchor_bytes"], "coarse_bytes": value["coarse_bytes"],
            "stages": stages, "total_symbols": int(value["total_symbols"]),
            "sigma_index_hist": {str(index): int(count) for index, count in sorted(Counter(indexes.tolist()).items())},
            "sigma_lowest_fraction": float(np.mean(indexes == 0)) if indexes.size else 0.0,
            "sigma_highest_fraction": float(np.mean(indexes == 95)) if indexes.size else 0.0,
            "sigma_min": float(all_sigma.min()) if all_sigma.size else 0.0, "sigma_max": float(all_sigma.max()) if all_sigma.size else 0.0,
            "sigma_abs_residual_spearman": spearman(all_sigma, all_abs_r),
            "mean_q": {"mean": float(all_mu.mean()) if all_mu.size else 0.0, "std": float(all_mu.std()) if all_mu.size else 0.0,
                       "min": int(all_mu.min()) if all_mu.size else 0, "max": int(all_mu.max()) if all_mu.size else 0},
            "mean_abs_residual": float(all_abs_r.mean()) if all_abs_r.size else 0.0,
            "mean_abs_symbol": float(all_abs_s.mean()) if all_abs_s.size else 0.0,
            "escape_symbols": sum(item["escape_symbols"] for item in value["stages"].values()),
            "escape_rate": sum(item["escape_symbols"] for item in value["stages"].values()) / value["total_symbols"] if value["total_symbols"] else 0.0,
            "input_channels": input_stats,
            "regions": {},
        }
        for region_name, region in value["regions"].items():
            result[method]["regions"][region_name] = {
                **region,
                "isolated_rans_bpv": 8.0 * region["isolated_payload_bytes"] / region["symbols"] if region["symbols"] else None,
                "mean_abs_symbol": region["abs_symbol_sum"] / region["symbols"] if region["symbols"] else None,
                "mean_abs_residual": region["abs_residual_sum"] / region["symbols"] if region["symbols"] else None,
            }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--p1a-run", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--c0-model", type=Path, required=True)
    parser.add_argument("--c1-model", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for row in read_rows(args.cohort, "val") if row["status"] == "included"]
    all_stats = {method: empty_method_stats() for method in METHODS}
    breakdown_rows = []
    for row in rows:
        case_id = row["anonymous_id"]
        volume = np.load(args.cache_dir / f"{case_id}.npy", mmap_mode="r", allow_pickle=False)
        for method, model_path in (("g0", None), ("c0", args.c0_model), ("c1", args.c1_model)):
            for index, image in enumerate(volume):
                if index % 8 == 0:
                    continue
                previous = volume[index - 1]
                case_stats = analyze_case(np.asarray(image), model_path, method, np.asarray(previous))
                merge_method_stats(all_stats[method], {method: case_stats}, method)
            if method == "g0":
                stream = args.p1a_run / "diagnostic_g0_streams" / f"{case_id}.mll"
                stream.parent.mkdir(parents=True, exist_ok=True)
                from .codec_g0 import encode as encode_g0
                encoded, _ = encode_g0(volume, int(row["BitsStored"]), group=8, levels=3)
                stream.write_bytes(encoded)
            else:
                stream = args.p1a_run / "streams" / ("c0_selected" if method == "c0" else "c1_selected") / f"{case_id}.mll"
            data = stream.read_bytes()
            meta, offsets, frames = frame_bytes(data, p1=(method != "g0"))
            stage_bytes = {name: 0 for name in STAGE_NAMES}
            anchors = 0
            coarse = 0
            for index, layer_frames in enumerate(frames):
                if index % 8 == 0:
                    anchors += layer_frames[0]
                else:
                    coarse += layer_frames[0]
                    for name, length in zip(STAGE_NAMES, layer_frames[1:]):
                        stage_bytes[name] += length
            final_stats = finalize_stats({method: all_stats[method]})[method]
            breakdown = {"anonymous_id": case_id, "method": method, "total_bytes": len(data),
                         "header_bytes": offsets[0], "anchor_bytes": anchors, "coarse_bytes": coarse}
            breakdown.update({f"{name}_frame_bytes": stage_bytes[name] for name in STAGE_NAMES})
            breakdown["rans_frame_bytes"] = sum(stage_bytes.values())
            breakdown["bypass_bytes_equiv"] = sum(final_stats["stages"][name]["bypass_bytes_equiv"] for name in STAGE_NAMES)
            breakdown_rows.append(breakdown)
    fieldnames = list(breakdown_rows[0])
    with (args.run_dir / "bits_breakdown.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader(); writer.writerows(breakdown_rows)
    (args.run_dir / "stats_all_methods.json").write_text(json.dumps(finalize_stats(all_stats), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(rows), "breakdown_rows": len(breakdown_rows), "out": str(args.run_dir)}, sort_keys=True))


if __name__ == "__main__":
    main()









