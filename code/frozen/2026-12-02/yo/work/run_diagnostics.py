"""Run and report paired, independently decoded A6 development-volume experiments."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from csv import DictWriter
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from prepare_diagnostics import ARMS, OUT, PANELS, a6, codec_release, load_volume, lock_plan, np, torch
from evaluate_external import ARCHIVES, hash_array, jpegxl
import diagnostic_codec as codec

SCRATCH = Path(__file__).resolve().parent / OUT.name
ACTIVE_ARMS = tuple(ARMS)


def development_jobs(panels, dataset):
    return [job for job in panels[dataset]["development"]
            if dataset != "mrnet" or job["group"] == "coronal"]


class Audit:
    def __init__(self, dataset="mrnet"):
        self.dist = np.zeros((4, 65536), dtype=np.int64)
        self.scale = np.zeros((3, 11), dtype=np.float64)
        self.groups = np.zeros(4, dtype=np.int64)
        self.dataset = dataset
        self.common_abs_sum = np.zeros(4, dtype=np.int64)
        self.common_n = 0

    def update(self, p, x, base, target, estimate, static, k, detail, settings):
        neural = x[:, -13] + p
        common = (target != 0) & (target != -2048) if self.dataset == "ct" else slice(None)
        self.common_n += len(target[common])
        for i, (hist, prediction) in enumerate(zip(self.dist, (base, neural, static, estimate))):
            absolute = np.abs(target - prediction)
            self.common_abs_sum[i] += absolute[common].sum()
            bins = np.bincount(np.minimum(absolute, 65535))
            hist[:len(bins)] += bins
        error = np.abs(target - estimate)
        self.scale[0] += np.bincount(k, minlength=11)
        self.scale[1] += np.bincount(k, weights=error, minlength=11)
        delta = (target - estimate).astype("<i2").astype(np.int32)
        wrapped_error = np.abs((delta + static).astype("<i2").astype(np.int32) - static)
        self.scale[2] += np.bincount(k, weights=wrapped_error, minlength=11)
        self.groups += np.bincount(np.searchsorted(settings["edges"], p, side="right"), minlength=4)

    def result(self):
        result = {}
        for name, histogram in zip(("MED", "neural_intensity", "static", "final"), self.dist):
            n = int(histogram.sum())
            quantiles = np.searchsorted(histogram.cumsum(), np.ceil(n * np.array([.5, .95, .99])))
            result[name] = {"n": n, "sum_abs": int(histogram @ np.arange(len(histogram))),
                            "median": int(quantiles[0]), "p95": int(quantiles[1]), "p99": int(quantiles[2])}
        return {"residuals": result, "common_residual_n": self.common_n,
                "common_residual_abs_sum": dict(zip(result, self.common_abs_sum.tolist())),
                "scale_counts": self.scale[0].astype(int).tolist(),
                "scale_sum_abs": self.scale[1].tolist(), "scale_range_input_sum_abs": self.scale[2].tolist(),
                "med_intensity_groups": self.groups.tolist()}


def profile(arm):
    dataset, trained_arm, constant = ARMS[arm]
    filename = OUT / "checkpoints" / trained_arm / f"{dataset}-calibrator.pt"
    model_hash = a6.digest(filename)
    meta = a6.read(filename.with_suffix(".json"))
    if (model_hash != meta["sha256"] or meta["split_sha256"] != a6.digest(OUT / "protocol.json")
            or meta["diagnostic_profile"]["arm"] != trained_arm
            or meta["pretrained_checkpoint"] is not None):
        raise ValueError(f"Training identity mismatch for {arm}")
    base = codec_release()["datasets"]["trabit"]
    cfg = {**base["config"], "dataset": dataset, "references": False, "arm": "external-diagnostic"}
    settings = {**base["settings"], "calibrator": filename.name, "calibrator_sha256": model_hash}
    assets = {"calibrator": {"path": str(filename), "sha256": model_hash, "bytes": filename.stat().st_size}}
    if constant:
        cfg["constant_value"] = constant
    normalization_hash = meta["diagnostic_profile"]["normalization_sha256"]
    if normalization_hash:
        norm = OUT / f"{dataset}-normalization.bin"
        if a6.digest(norm) != normalization_hash:
            raise ValueError(f"Normalization identity mismatch for {arm}")
        assets["normalization"] = {"path": str(norm), "sha256": normalization_hash, "bytes": norm.stat().st_size}
    modes = ("axial", "coronal", "sagittal") if dataset == "mrnet" else ("CT-2",)
    return {"config": cfg, "settings": settings, "assets": assets, "modalities": modes}


def start_worker():
    a6.impl.vc.pilot.initialize()


def decode_worker(path, arm, group):
    preset = profile(arm)
    dataset = ARMS[arm][0]
    stream = path.read_bytes()
    start = perf_counter()
    reconstructed, _ = codec.decode(stream, "cuda", {}, presets={dataset: preset}, expected_stream=(dataset, group))
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if dataset == "mrnet":
        if not 0 <= reconstructed.min() <= reconstructed.max() <= 255:
            raise ValueError("Decoded MRNet values outside uint8")
        reconstructed = reconstructed.astype(np.uint8)
    return {"source_sha256": hash_array(reconstructed), "dtype": reconstructed.dtype.str,
            "shape": list(reconstructed.shape), "seconds": elapsed, "stream_sha256": codec.sha_bytes(stream)}


def spatial_support(source):
    from scipy.ndimage import binary_propagation
    mask = source == -2048
    shell = np.zeros(mask.shape[1:], dtype=bool)
    shell[[0, -1], :] = True
    shell[:, [0, -1]] = True
    h, w = shell.shape
    connected = sum(np.count_nonzero(binary_propagation(mask_plane & shell, mask=mask_plane))
                    for mask_plane in mask)
    central = mask[:, h//4:3*h//4, w//4:3*w//4]
    return {"constant_voxels": int(mask.sum()), "constant_on_xy_perimeter": int(mask[:, shell].sum()),
            "perimeter_connected_constant": int(connected), "central_xy_voxels": int(central.size),
            "central_xy_constant_voxels": int(central.sum()), "xy_perimeter_voxels": len(mask) * int(shell.sum())}


def evaluate(arm, job, source, decoder):
    preset = profile(arm)
    constant = ARMS[arm][2]
    dataset, mode = job["dataset"], job["group"]
    proof = SCRATCH / arm / mode / (job["case"] + ".json")
    stream_path = proof.with_suffix(".stream")
    identity = {key: value["sha256"] for key, value in preset["assets"].items()}
    source_hash = hash_array(source)
    if proof.exists():
        row = a6.read(proof)
        if (row["job"] != job or row["assets"] != identity or row["source_sha256"] != source_hash
                or not row["exact"] or a6.digest(stream_path) != row["decode"]["stream_sha256"]):
            raise ValueError(f"Prior evidence mismatch for {arm}/{job['member']}")
        return row
    integer = source.astype("<i2", copy=False)
    support = integer != constant
    audit = Audit(dataset)
    start = perf_counter()
    predictor = codec.Predictor(preset["config"], mode, "cuda", {}, support, preset=preset)
    stream, cost, _, _ = codec.encode(integer, predictor, mode, audit=audit)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    a6.atomic_data(stream_path, stream)
    print(f"decoding {arm} {job['member']}", flush=True)
    decoded = decoder.submit(decode_worker, stream_path, arm, mode).result()
    if (decoded["source_sha256"] != source_hash or decoded["dtype"] != source.dtype.str
            or decoded["shape"] != list(source.shape) or decoded["stream_sha256"] != codec.sha_bytes(stream)):
        raise ValueError(f"Independent decode mismatch for {arm}/{job['member']}")
    row = {"arm": arm, "job": job, "assets": identity, "source_sha256": source_hash, "exact": True,
           "voxels": int(source.size), "supported_voxels": int(support.sum()),
           "bytes": len(stream), "encode_seconds_including_audit": seconds,
           "decode": decoded, "ledger": cost, "audit": audit.result()}
    a6.write(proof, row)
    print(f"verified {arm} {job['member']} {8*len(stream)/source.size:.5f} bpv", flush=True)
    return row


def summed_metrics(rows):
    sums = {key: sum(row["ledger"][key] for row in rows)
            for key in ("mask_bytes", "coefficient_raw_bytes", "coefficient_brotli_marginal_bytes",
                        "coarse_bytes", "entropy_bytes", "rounding_bytes")}
    sums.update(voxels=sum(r["voxels"] for r in rows), bytes=sum(r["bytes"] for r in rows),
                exact=sum(r["exact"] for r in rows))
    numbers = [row["audit"] for row in rows]
    sums["residual_mae"] = {key: sum(a["residuals"][key]["sum_abs"] for a in numbers)
                            / max(1, sum(a["residuals"][key]["n"] for a in numbers))
                            for key in ("MED", "neural_intensity", "static", "final")}
    sums["common_residual_voxels"] = sum(a["common_residual_n"] for a in numbers)
    sums["common_residual_mae"] = {
        key: sum(a["common_residual_abs_sum"][key] for a in numbers) / max(1, sums["common_residual_voxels"])
        for key in sums["residual_mae"]
    }
    sums["med_intensity_groups"] = np.sum([a["med_intensity_groups"] for a in numbers], axis=0).tolist()
    counts, errors, range_errors = (np.sum([a[key] for a in numbers], axis=0)
                                    for key in ("scale_counts", "scale_sum_abs", "scale_range_input_sum_abs"))
    sums["scale_calibration"] = [
        {"k": k, "count": int(n), "observed_final_mae": float(e/n), "adaptive_range_mae": float(r/n),
         "training_proxy_scale": float(64*np.exp((k-5)/2.4))}
        for k, (n, e, r) in enumerate(zip(counts, errors, range_errors)) if n
    ]
    return sums


def write_summary(rows, panels, baseline, spatial):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    counts = {name: len(development_jobs(panels, ARMS[name][0])) for name in ACTIVE_ARMS}
    summary = {}
    libraries = sum(row["bytes"] for row in codec_release()["libraries"].values())
    for arm, group in groups.items():
        result = summed_metrics(group)
        assets = profile(arm.split("/")[0])["assets"]
        shared = libraries + sum(e["bytes"] for e in assets.values())
        result.update(stream_bpv=8*result["bytes"]/result["voxels"],
                      inclusive_bpv=8*(result["bytes"]+shared)/result["voxels"],
                      shared_bytes=shared, normalization_bytes=assets.get("normalization", {}).get("bytes", 0))
        summary[arm] = result
    comparisons = {}
    for treatment, reference in (("M1", "M0"), ("C1", "C0"), ("C2", "C0"),
                                 ("C3", "C1"), ("C3", "C2"), ("C3", "C0")):
        left = {r["job"]["member"]: r for r in groups.get(treatment, [])}
        right = {r["job"]["member"]: r for r in groups.get(reference, [])}
        common = sorted(set(left) & set(right))
        if not common:
            continue
        if any(left[k]["source_sha256"] != right[k]["source_sha256"] for k in common):
            raise ValueError("A paired comparison includes different input bytes")
        delta = sum(left[k]["bytes"] - right[k]["bytes"] for k in common)
        voxels = sum(left[k]["voxels"] for k in common)
        overhead = summary[treatment]["shared_bytes"] - summary[reference]["shared_bytes"]
        comparisons[f"{treatment} vs {reference}"] = {"volumes": len(common), "stream_delta_bytes": delta,
                                                        "stream_delta_bpv": 8*delta/voxels,
                                                        "inclusive_delta_bytes": delta + overhead,
                                                        "inclusive_delta_bpv": 8*(delta+overhead)/voxels}
    interaction_sets = [
        {r["job"]["member"]: r for r in groups.get(arm, [])}
        for arm in ("C3", "C2", "C1", "C0")
    ]
    common = sorted(set.intersection(*(set(volume_set) for volume_set in interaction_sets)))
    if common:
        delta = sum(sign * volume_set[source]["bytes"] for source in common
                    for sign, volume_set in zip((1, -1, -1, 1), interaction_sets))
        voxels = sum(interaction_sets[0][key]["voxels"] for key in common)
        shared_delta = sum(sign * summary[arm]["shared_bytes"]
                           for sign, arm in zip((1, -1, -1, 1), ("C3", "C2", "C1", "C0")))
        comparisons["CT 交互项"] = {"volumes": len(common), "stream_delta_bytes": delta,
                                   "stream_delta_bpv": 8*delta/voxels, "inclusive_delta_bytes": delta+shared_delta,
                                   "inclusive_delta_bpv": 8*(delta+shared_delta)/voxels}
    done = len(rows) == sum(counts[name] for name in ACTIVE_ARMS)
    a6.write(OUT / "summary.json", {"complete": done, "counts": counts, "arms": summary, "paired": comparisons,
                                   "jpegxl": baseline, "ct_constant_spatial": spatial})
    if rows:
        fields = ("arm", "member", "voxels", "supported_voxels", "bytes", "mask_bytes",
                  "coefficient_raw_bytes", "coefficient_brotli_marginal_bytes", "coarse_bytes",
                  "entropy_bytes", "rounding_bytes", "decode_seconds", "exact", "source_sha256")
        temporary = OUT / "volumes.csv.part"
        with temporary.open("w", encoding="utf-8-sig", newline="") as file:
            writer = DictWriter(file, fields)
            writer.writeheader()
            for row in rows:
                record = {key: row.get(key, row["ledger"].get(key)) for key in fields}
                record.update(member=row["job"]["member"], decode_seconds=row["decode"]["seconds"])
                writer.writerow(record)
        temporary.replace(OUT / "volumes.csv")
    render_report(summary, comparisons, counts, spatial, panels, done)


def render_report(summary, comparisons, counts, spatial, panels, done):
    mr = "、".join(panels["mrnet"]["development_cases"])
    ct = "、".join(panels["ct"]["development_cases"])
    lines = ["# MaskLink A6 开发集诊断", "",
             "所有码流均已通过独立解码。" if done else "实验进行中。表格按已通过独立解码的整卷更新。", "",
             f"MRNet 开发评测使用 {mr} 两例的 Coronal 卷。CT‑2 开发病例为 {ct}。"
             "各权重均从头训练 4,200 步，MRNet 拟合集包含三个方向。所有开发病例均从拟合中按病例剔除。"
             "已有正式测试队列曾用于评估。", "",
             "| 配置 | 无损验证 | 完整码流 bpv | 含共享资源 bpv | 掩码字节 | 拟合系数边际字节 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in ACTIVE_ARMS:
        if name in summary:
            row = summary[name]
            lines += [f"| {name} | {row['exact']}/{counts[name]} | {row['stream_bpv']:.5f} | {row['inclusive_bpv']:.5f} | "
                      f"{row['mask_bytes']:,} | {row['coefficient_brotli_marginal_bytes']:,} |"]
        else:
            lines += [f"| {name} | 0/{counts[name]} | — | — | — | — |"]
    lines += ["", "| 配对差值 | 整卷数 | 码流 Δbpv | 含共享资源 Δbpv |", "|---|---:|---:|---:|"]
    for key, row in comparisons.items():
        lines.append(f"| {key} | {row['volumes']} | {row['stream_delta_bpv']:+.5f} | {row['inclusive_delta_bpv']:+.5f} |")
    lines += ["", "| 配置 | MED MAE | 量化神经强度 MAE | 静态预测 MAE | 最终预测 MAE |",
              "|---|---:|---:|---:|---:|"]
    for name in ACTIVE_ARMS:
        if name in summary:
            errors = summary[name]["common_residual_mae"]
            lines.append(f"| {name} | " + " | ".join(f"{error:.3f}" for error in errors.values()) + " |")
    lines += ["", "CT 残差表使用各支撑配置共同编码的 polyphase 位置，原始体素值 0 和 −2048 从这里的 MAE 排除。"]
    if spatial:
        lines += ["", "## CT 恒定值的空间分布", "", "| 病例 | −2048 体素 | 面内边缘连通占比 | 中央区域 −2048 占比 |",
                  "|---|---:|---:|---:|"]
        for case, item in spatial.items():
            lines.append(f"| {case} | {item['constant_voxels']:,} | "
                         f"{100*item['perimeter_connected_constant']/max(1,item['constant_voxels']):.2f}% | "
                         f"{100*item['central_xy_constant_voxels']/item['central_xy_voxels']:.2f}% |")
    lines += ["", "码流含分组、掩码和整数粗层。归一化参数以两个 float64 序列化，共 16 字节，计入共享资源。"
              "拟合系数边际字节是保留其余数据时移除系数包引起的 Brotli 大小差。"
              "CT 恒定值配置从最粗层起跳过 −2048，粗层其余位置用 Zstandard 打包，粗层字节另列于明细。", "",
              "残差按 MED、量化神经强度、静态预测、最终预测记录。尺度表按实际索引统计最终绝对残差及传入算术编码器的绝对残差。"
              "训练代理尺度是与损失对应的 64 exp((k−5)/2.4)。", ""]
    a6.atomic_data(OUT / "results.md", "\n".join(lines).encode("utf-8"))


def run(dataset):
    start_worker()
    with ExitStack() as stack:
        archives = {name: stack.enter_context(ZipFile(path)) for name, path in ARCHIVES.items()}
        _, panels = lock_plan(archives)
        baseline_path = OUT / "jpegxl-and-spatial.json"
        previous = a6.read(baseline_path) if baseline_path.exists() else {}
        baseline, spatial = previous.get("jpegxl", {}), previous.get("spatial", {})
        rows = []
        for arm in ACTIVE_ARMS:
            domain = ARMS[arm][0]
            if domain != dataset:
                for job in development_jobs(panels, domain):
                    path = SCRATCH / arm / job["group"] / (job["case"] + ".json")
                    if path.exists():
                        rows.append(a6.read(path))
        development = development_jobs(panels, dataset)
        arm_ids = [arm for arm in ACTIVE_ARMS if ARMS[arm][0] == dataset]
        with ProcessPoolExecutor(max_workers=1, initializer=start_worker) as decoder:
            for job in development:
                source, _ = load_volume(archives[dataset], job)
                if job["member"] not in baseline:
                    baseline[job["member"]] = jpegxl(source)
                if dataset == "ct" and job["case"] not in spatial:
                    spatial[job["case"]] = spatial_support(source)
                a6.write(baseline_path, {"jpegxl": baseline, "spatial": spatial})
                for arm in arm_ids:
                    print(f"encoding {arm} {job['member']}", flush=True)
                    rows.append(evaluate(arm, job, source, decoder))
                    write_summary(rows, panels, baseline, spatial)


if __name__ == "__main__":
    dataset, = sys.argv[1:]
    if dataset not in PANELS:
        raise ValueError(f"Unknown domain {dataset}")
    run(dataset)

