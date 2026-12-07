"""Paired stability check of frozen entropy recipes on a training-domain panel."""
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from itertools import zip_longest
from zipfile import ZipFile

from capture_entropy import OUT, STATE, a6, codec, hash_array, profile
from evaluate_external import ARCHIVES, OUT as FORMAL, codec_release, jpegxl, jpegxl_decode, load_volume
from evaluate_frozen_entropy import encode_pair
from prepare_diagnostics import OUT as DIAGNOSTICS
from replay_entropy import decode_selected

DEST = OUT / "stability"
SCRATCH = STATE / "stability"
MODES = ("E0", "selected", "no_neural", "JPEG XL")


def freeze():
    plans = a6.read(DIAGNOSTICS / "protocol.json")["datasets"]
    prior = a6.read(OUT / "protocol.json")
    formal = a6.read(FORMAL / "split.json")["datasets"]
    choices = a6.read(OUT / "frozen-candidates.json")
    selections = {}
    for domain, arm in (("mrnet", "M0"), ("ct", "C2")):
        reserved = {item["case"] for split in ("development", "calibration")
                    for item in prior[split] if item["dataset"] == domain}
        known = {item["case"] for split in ("test", "held_out") for item in formal[domain][split]}
        eligible = [item for item in plans[domain]["fit"]
                    if item["case"] not in reserved | known and
                    (domain == "ct" or item["group"] == "coronal")]
        eligible.sort(key=lambda item: sha256(f'entropy-stability:42:{domain}:{item["case"]}'.encode()).digest())
        selections[domain] = [{**item, "arm": arm} for item in eligible[:6]]
        if len({item["case"] for item in selections[domain]}) != 6:
            raise ValueError("Stability set does not contain six distinct cases")
    queue = [job for pair in zip_longest(*selections.values()) for job in pair if job is not None]
    manifest = {
        "scope": "Training-domain stability check. The selected cases were used to fit the fixed neural weights.",
        "selection_rule": "First six distinct training cases by SHA-256 with seed 42. Excludes prior selection and calibration cases, plus formal and held-out cases.",
        "control": "Disable both neural heads. Preserve support and statistical prediction with per-volume fit. E0 uses the existing non-neural scale estimate.",
        "coding_scope": "Full voxel streams, with recipe headers included. Source NPY and NIfTI headers excluded.",
        "candidates": choices, "cases": queue,
    }
    a6.write(DEST / "manifest.json", manifest, immutable=True)
    return manifest


def no_neural_profile(job):
    preset = profile(job["arm"])
    preset["config"].update(intensity=False, scale=False)
    preset["assets"] = {}
    return preset


def encode_control(source, job):
    preset = no_neural_profile(job)
    integer = source.astype("<i2", copy=False)
    mask = integer != preset["config"].get("constant_value", 0)
    model = codec.Predictor(preset["config"], job["group"], "cuda", {}, mask, preset=preset)
    stream, _, _, _ = codec.encode(integer, model, job["group"])
    return stream


def verify(job, directory, expected, shape, dtype):
    dataset, group = job["dataset"], job["group"]
    sizes = {}
    stream_hashes = {}
    for mode in MODES:
        stream = (directory / (mode + ".stream")).read_bytes()
        sizes[mode] = len(stream)
        stream_hashes[mode] = codec.sha_bytes(stream)
        if mode == "selected":
            decode_selected(job, stream, expected)
            continue
        if mode == "JPEG XL":
            rebuilt = jpegxl_decode(stream)
        else:
            preset = no_neural_profile(job) if mode == "no_neural" else profile(job["arm"])
            rebuilt, _ = codec.decode(stream, "cuda", {}, presets={dataset: preset}, expected_stream=(dataset, group))
            if dataset == "mrnet":
                if not 0 <= rebuilt.min() <= rebuilt.max() <= 255:
                    raise ValueError("MRNet reconstruction exceeds uint8")
                rebuilt = rebuilt.astype("u1")
        if tuple(rebuilt.shape) != tuple(shape) or rebuilt.dtype.str != dtype or hash_array(rebuilt) != expected:
            raise ValueError(f"Independent decode failed for {mode}, {group}, {job['case']}")
    return {"sizes": sizes, "stream_sha256": stream_hashes, "source_sha256": expected, "exact": True}


def evaluate(job, archive, choice, decoder):
    dataset, case = job["dataset"], job["case"]
    directory = SCRATCH / dataset / case
    proof = directory / "proof.json"
    if proof.exists():
        row = a6.read(proof)
        if (row["job"] != job or row["candidate"] != choice["mode"] or not row["exact"]
            or any(a6.digest(directory / (mode + ".stream")) != row["stream_sha256"][mode] for mode in MODES)):
            raise ValueError(f"Existing proof differs for {case}")
        return row
    print("encoding", dataset, case, flush=True)
    source, _ = load_volume(archive, job)
    jpegxl(source, save_path=directory / "JPEG XL.stream")
    e0, selected = encode_pair(source, job, choice["recipe"])
    a6.atomic_data(directory / "E0.stream", e0)
    a6.atomic_data(directory / "selected.stream", selected)
    control = encode_control(source, job)
    a6.atomic_data(directory / "no_neural.stream", control)
    print("decoding", dataset, case, flush=True)
    row = decoder.submit(verify, job, directory, hash_array(source), source.shape, source.dtype.str).result()
    row.update(job=job, candidate=choice["mode"], voxels=int(source.size))
    a6.write(proof, row)
    print("verified", dataset, case, row["sizes"], flush=True)
    return row


def report(rows, manifest):
    stats = {}
    records = []
    library_bytes = sum(row["bytes"] for row in codec_release()["libraries"].values())
    for domain, choice in manifest["candidates"].items():
        subset = [row for row in rows if row["job"]["dataset"] == domain]
        if not subset:
            continue
        voxels = sum(row["voxels"] for row in subset)
        totals = {mode: sum(row["sizes"][mode] for row in subset) for mode in MODES}
        arm = subset[0]["job"]["arm"]
        asset_bytes = sum(asset["bytes"] for asset in profile(arm)["assets"].values())
        overhead = {"E0": library_bytes + asset_bytes, "selected": library_bytes + asset_bytes,
                    "no_neural": library_bytes}
        stats[domain] = {
            "verified": len(subset), "target": 6, "candidate": choice["mode"], "voxels": voxels,
            "stream_bytes": totals,
            "stream_bpv": {mode: 8 * value / voxels for mode, value in totals.items()},
            "shared_a6_bytes": overhead,
            "a6_package_bpv": {mode: 8 * (totals[mode] + value) / voxels for mode, value in overhead.items()},
            "candidate_savings_pct": 100 * (1 - totals["selected"] / totals["E0"]),
            "candidate_wins_vs_e0": sum(row["sizes"]["selected"] < row["sizes"]["E0"] for row in subset),
        }
        for row in subset:
            records.append({"dataset": domain, "case": row["job"]["case"], "voxels": row["voxels"],
                            **{mode + " bytes": row["sizes"][mode] for mode in MODES},
                            "source_sha256": row["source_sha256"], "all_exact": row["exact"]})
    complete = len(rows) == len(manifest["cases"])
    a6.write(DEST / "summary.json", {"complete": complete, "scope": manifest["scope"], "datasets": stats})
    if records:
        temporary = DEST / "volumes.csv.part"
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(DEST / "volumes.csv")
    lines = ["# 冻结熵编码配置的训练域稳定性验证", "",
             "全部 12 卷的四种码流均通过独立逐体素验收。" if complete else "评测进行中，汇总仅计通过独立解码的卷。", "",
             "每个数据域固定抽取六例，按病例排除了先前的配置选择及尺度校准病例。六例均属于现有权重的神经拟合集，因此结果属于训练域验证。MRNet 只评测 Coronal。", "",
             "| 数据域 | 卷数 | E0 | 冻结配置 | 无神经校正 E0 | JPEG XL | 冻结配置胜出卷数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    names = {"mrnet":"MRNet Coronal", "ct":"MosMedData CT‑2"}
    for key, row in stats.items():
        rates = " | ".join(f"{row['stream_bpv'][mode]:.5f}" for mode in MODES)
        lines.append(f"| {names[key]} | {row['verified']}/6 | {rates} | {row['candidate_wins_vs_e0']}/{row['verified']} |")
    lines += ["", "单位为位/体素，按体素数汇总。CT 各 A6 配置采用 −2048 恒定值支撑。无神经校正组关闭强度与尺度头，使用既有非神经尺度估计和原 E0，逐卷重新拟合统计系数。共享 A6 权重和原生库的计费另列于 JSON。", ""]
    a6.atomic_data(DEST / "results.md", "\n".join(lines).encode("utf-8"))


def run():
    a6.impl.vc.pilot.initialize()
    plan = freeze()
    rows = []
    report(rows, plan)
    with ExitStack() as stack, ProcessPoolExecutor(
        max_workers=1, initializer=a6.impl.vc.pilot.initialize
    ) as decoder:
        archives = {name: stack.enter_context(ZipFile(path)) for name, path in ARCHIVES.items()}
        for job in plan["cases"]:
            domain = job["dataset"]
            rows.append(evaluate(job, archives[domain], plan["candidates"][domain], decoder))
            report(rows, plan)


if __name__ == "__main__":
    run()

