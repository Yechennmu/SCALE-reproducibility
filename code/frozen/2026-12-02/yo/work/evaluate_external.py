"""Frozen MaskLink A6 transfer to archived MRNet and chest CT volumes."""
import argparse
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from csv import DictWriter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path, PurePosixPath
import sys
from time import perf_counter
from zipfile import ZipFile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import imagecodecs
import nibabel
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "masklink-a6-from-scratch"
STATE = HERE / "masklink-a6-from-scratch"
RELEASE_ROOT = Path(r"C:\Users\chenye\Documents\Codex\2026-11-25\trabit")
sys.path.insert(0, str(RELEASE_ROOT / "outputs" / "masklink-a6"))
import codec_a6 as a6

ARCHIVES = {
    "mrnet": Path.home() / "Downloads" / "MRNet_ Knee MRI's_files.zip",
    "ct": Path.home() / "Downloads" / "archive.zip",
}
PLANES = ("axial", "coronal", "sagittal")
CT_GROUPS = ("CT-2", "CT-3", "CT-4")
SEED = 42
PRESETS = ("mrnet", "ct")
INITIALIZATION = "Calibrator() with fresh seeded parameters"
DECODE_PRESETS = None


def hash_array(array):
    return sha256(np.ascontiguousarray(array)).hexdigest()


def input_plan(archives):
    plan = {}
    for dataset, archive in archives.items():
        groups = defaultdict(dict)
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = PurePosixPath(info.filename)
            group, filename = name.parts
            allowed = PLANES if dataset == "mrnet" else CT_GROUPS
            suffix = ".npy" if dataset == "mrnet" else ".nii"
            if group not in allowed or name.suffix != suffix or group in groups[name.stem]:
                raise ValueError(f"Unexpected archive member {name}")
            groups[name.stem][group] = {
                "dataset": dataset, "group": group, "case": name.stem, "member": info.filename,
                "crc32": f"{info.CRC:08x}", "file_bytes": info.file_size,
            }
        if dataset == "mrnet" and (len(groups) != 1250 or any(set(g) != set(PLANES) for g in groups.values())):
            raise ValueError("Incomplete MRNet three-plane case list")
        if dataset == "ct" and Counter(g for case in groups.values() for g in case) != {
            "CT-2": 125, "CT-3": 45, "CT-4": 2,
        }:
            raise ValueError("CT group counts differ")
        if dataset == "mrnet":
            if set(groups) != {f"{case:04d}" for case in range(1250)}:
                raise ValueError("MRNet IDs are not contiguous from 0000 to 1249")
            split = {case: ("train" if int(case) < 1130 else "test") for case in groups}
        else:
            if len(groups) != 172:
                raise ValueError("MosMedData case identifiers overlap groups")
            labels = {"CT-2": "train", "CT-3": "test", "CT-4": "held_out"}
            split = {case: labels[next(iter(group))] for case, group in groups.items()}
        sections = {"train": [], "test": [], "held_out": []}
        for case in sorted(groups):
            sections[split[case]].extend(groups[case][key] for key in sorted(groups[case]))
        plan[dataset] = sections
    return plan


def load_volume(archive, job):
    content = archive.read(job["member"])
    if job["dataset"] == "mrnet":
        source = np.load(BytesIO(content), allow_pickle=False)
        if source.dtype != np.uint8 or source.shape[1:] != (256, 256):
            raise ValueError(f"Unexpected MRNet array {source.shape}, {source.dtype}")
        metadata = {}
    else:
        image = nibabel.Nifti1Image.from_bytes(content)
        if image.get_data_dtype() != np.dtype("<i2") or image.shape[:2] != (512, 512):
            raise ValueError(f"Unexpected CT array {image.shape}, {image.get_data_dtype()}")
        source = np.ascontiguousarray(image.dataobj.get_unscaled().transpose(2, 1, 0))
        metadata = {"slope": float(image.dataobj.slope), "intercept": float(image.dataobj.inter),
                    "spacing_xyz": [float(value) for value in image.header.get_zooms()]}
    if source.ndim != 3 or not source.size:
        raise ValueError("Expected a nonempty stack of slices")
    return np.ascontiguousarray(source), metadata


def jpegxl(source, save_path=None):
    pilot = a6.impl.vc.pilot
    start = perf_counter()
    if source.dtype == np.uint8:
        frames = [imagecodecs.jpegxl_encode(plane, lossless=True, bitspersample=8, numthreads=1)
                  for plane in source]
        payload = b"".join((pilot.JXL_HEADER.pack(b"JXL08LS1", len(frames)),
                            *(pilot.JXL_LENGTH.pack(len(frame)) for frame in frames), *frames))
        encode_seconds = perf_counter() - start
        start = perf_counter()
        decoded = jpegxl_decode(payload)
    else:
        payload = pilot.jpegxl_encode(source)
        encode_seconds = perf_counter() - start
        start = perf_counter()
        decoded = pilot.jpegxl_decode(payload)
    decode_seconds = perf_counter() - start
    if decoded.dtype != source.dtype or decoded.shape != source.shape or hash_array(decoded) != hash_array(source):
        raise ValueError("JPEG XL lossless check failed")
    if save_path is not None:
        a6.atomic_data(save_path, payload)
    return {"bytes": len(payload), "encode_seconds": encode_seconds, "decode_seconds": decode_seconds,
            "stream_sha256": sha256(payload).hexdigest(), "exact": True}


def jpegxl_decode(payload):
    pilot = a6.impl.vc.pilot
    magic, count = pilot.JXL_HEADER.unpack_from(payload)
    if magic != b"JXL08LS1":
        return pilot.jpegxl_decode(payload)
    end = pilot.JXL_HEADER.size + count * pilot.JXL_LENGTH.size
    if not count or end > len(payload):
        raise ValueError("Invalid 8-bit JPEG XL stack")
    lengths = pilot.JXL_LENGTH.iter_unpack(payload[pilot.JXL_HEADER.size:end])
    layers = []
    for (length,) in lengths:
        if not length or end + length > len(payload):
            raise ValueError("Invalid JPEG XL packet boundary")
        layers.append(imagecodecs.jpegxl_decode(payload[end:end + length], numthreads=1))
        end += length
    if end != len(payload):
        raise ValueError("Invalid JPEG XL packet boundaries")
    return np.stack(layers)


@lru_cache
def codec_release():
    release = a6.read(a6.RELEASE)
    for resource in (release["code"], release["entrypoint"], *release["libraries"].values()):
        path = RELEASE_ROOT / resource["path"]
        if path.stat().st_size != resource["bytes"] or a6.digest(path) != resource["sha256"]:
            raise ValueError(f"A6 codec dependency changed: {path}")
    return release


def external_presets(datasets=PRESETS):
    base = codec_release()["datasets"]["trabit"]
    result = {}
    for dataset in datasets:
        modes = PLANES if dataset == "mrnet" else ("CT-3",)
        checkpoint = OUT / "checkpoints" / f"{dataset}-calibrator.pt"
        metadata = a6.read(checkpoint.with_suffix(".json"))
        fingerprint = a6.digest(checkpoint)
        if metadata["sha256"] != fingerprint or metadata["release_sha256"] != a6.digest(a6.RELEASE):
            raise ValueError(f"Checkpoint identity differs for {dataset}")
        if metadata["split_sha256"] != a6.digest(OUT / "split.json"):
            raise ValueError(f"Training split fingerprint differs for {dataset}")
        if metadata.get("initialization") != INITIALIZATION or metadata.get("pretrained_checkpoint") is not None:
            raise ValueError(f"Checkpoint for {dataset} was not trained from scratch")
        preset = {
            "config": deepcopy(base["config"]),
            "settings": deepcopy(base["settings"]),
            "modalities": list(modes),
            "assets": {"calibrator": {"path": str(checkpoint), "sha256": fingerprint,
                                      "bytes": checkpoint.stat().st_size}},
        }
        preset["settings"].update(calibrator=checkpoint.name, calibrator_sha256=fingerprint)
        preset["config"].update(dataset=dataset, references=False, arm="external-from-scratch")
        result[dataset] = preset
    return result


def init(datasets=PRESETS):
    a6.impl.vc.pilot.initialize()
    return external_presets(datasets)


def init_decoder():
    global DECODE_PRESETS
    DECODE_PRESETS = init()


def decode_worker(path, dataset, group):
    payload = path.read_bytes()
    a6.impl.torch.cuda.synchronize()
    start = perf_counter()
    decoded, _ = a6.impl.decode(payload, "cuda", {}, presets=DECODE_PRESETS, expected_stream=(dataset, group))
    a6.impl.torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if dataset == "mrnet":
        if decoded.min() < 0 or decoded.max() > 255:
            raise ValueError("Reconstructed MRNet array is outside uint8")
        decoded = decoded.astype(np.uint8)
    return {"source_sha256": hash_array(decoded), "shape": list(decoded.shape),
            "dtype": decoded.dtype.str, "decode_seconds": elapsed,
            "stream_sha256": sha256(payload).hexdigest()}


def evaluate(job, archive, presets, release_hash, decoder):
    dataset, group, case = (job[key] for key in ("dataset", "group", "case"))
    proof = STATE / "proofs" / dataset / group / (case + ".json")
    path = proof.with_suffix(".stream")
    checkpoint_hash = presets[dataset]["settings"]["calibrator_sha256"]
    if proof.exists():
        result = a6.read(proof)
        if (result["job"] != job or result["release_sha256"] != release_hash or not result["exact"]
                or result["checkpoint_sha256"] != checkpoint_hash
                or not result["jpegxl"]["exact"]
                or any(result[key] != result["decode"][key]
                       for key in ("source_sha256", "shape", "dtype", "stream_sha256"))
                or result["bytes"] != path.stat().st_size or result["stream_sha256"] != a6.digest(path)):
            raise ValueError(f"Previous proof differs for {job['member']}")
        return result
    source, source_metadata = load_volume(archive, job)
    source_hash = hash_array(source)
    baseline = jpegxl(source)
    print(f"encoding {dataset} {group} {case} {source.shape}", flush=True)
    compatible = source.astype("<i2", copy=False)
    preset = presets[dataset]
    a6.impl.torch.cuda.synchronize()
    start = perf_counter()
    predictor = a6.impl.Predictor(preset["config"], group, "cuda", {}, compatible != 0, preset)
    payload, ledger, _, _ = a6.impl.encode(compatible, predictor, group)
    a6.impl.torch.cuda.synchronize()
    elapsed = perf_counter() - start
    a6.atomic_data(path, payload)
    print(f"independent decode {dataset} {group} {case}", flush=True)
    decoded = decoder.submit(decode_worker, path, dataset, group).result()
    payload_hash = sha256(payload).hexdigest()
    if (decoded["source_sha256"] != source_hash or decoded["dtype"] != source.dtype.str
            or decoded["shape"] != list(source.shape) or decoded["stream_sha256"] != payload_hash):
        raise ValueError(f"MaskLink A6 lossless check failed for {job['member']}")
    result = {"job": job, "release_sha256": release_hash, "checkpoint_sha256": checkpoint_hash,
              "exact": True, "shape": list(source.shape),
              "dtype": source.dtype.str, "voxels": int(source.size), "voxel_bytes": source.nbytes,
              "source_sha256": source_hash, "source_metadata": source_metadata, "bytes": len(payload),
              "stream_sha256": payload_hash, "encode_seconds": elapsed, "decode": decoded,
              "jpegxl": baseline, "ledger": ledger}
    a6.write(proof, result)
    print(f"verified {dataset} {group} {case} A6={8 * len(payload) / source.size:.6f} bpv "
          f"JPEGXL={8 * baseline['bytes'] / source.size:.6f} bpv "
          f"encode={elapsed:.2f}s decode={decoded['decode_seconds']:.2f}s", flush=True)
    return result


def summarize(rows, total, shared_bytes, output):
    groups = defaultdict(list)
    for row in rows:
        dataset = row["job"]["dataset"]
        groups[dataset].append(row)
        groups[f"{dataset}/{row['job']['group']}"].append(row)
    summary = {}
    for label, values in groups.items():
        size = sum(row["bytes"] for row in values)
        jpeg = sum(row["jpegxl"]["bytes"] for row in values)
        voxels = sum(row["voxels"] for row in values)
        original_bytes = sum(row["voxel_bytes"] for row in values)
        summary[label] = {
            "verified_cases": len({row["job"]["case"] for row in values}),
            "verified_volumes": len(values), "target_volumes": total[label], "voxels": voxels,
            "voxel_bytes": original_bytes, "a6_bytes": size, "jpegxl_bytes": jpeg,
            "a6_bpv": 8 * size / voxels, "jpegxl_bpv": 8 * jpeg / voxels,
            "a6_compression_ratio": original_bytes / size,
            "a6_savings_pct_vs_jpegxl": 100 * (1 - size / jpeg),
            "a6_volume_wins": sum(row["bytes"] < row["jpegxl"]["bytes"] for row in values),
            "a6_mean_encode_seconds": sum(row["encode_seconds"] for row in values) / len(values),
            "a6_mean_decode_seconds": sum(row["decode"]["decode_seconds"] for row in values) / len(values),
        }
        archive_bytes = size + shared_bytes[label.split("/")[0]]
        summary[label].update(a6_archive_bytes=archive_bytes, a6_archive_bpv=8 * archive_bytes / voxels)
    complete = len(rows) == sum(total[key] for key in PRESETS)
    a6.write(output / "summary.json", {"complete": complete,
                                     "groups": summary, "target_volumes": dict(total),
                                     "shared_model_and_libraries_bytes": shared_bytes})
    if not rows:
        return
    fields = ("dataset", "group", "case", "member", "shape", "dtype", "voxels", "voxel_bytes", "bytes",
              "jpegxl_bytes", "source_sha256", "stream_sha256", "encode_seconds", "decode_seconds", "exact")
    temp = output / "volumes.csv.part"
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            record = {key: row[key] for key in fields if key in row}
            record.update({key: row["job"][key] for key in fields if key in row["job"]})
            record.update(shape="x".join(map(str, row["shape"])), jpegxl_bytes=row["jpegxl"]["bytes"],
                          decode_seconds=row["decode"]["decode_seconds"])
            writer.writerow(record)
    temp.replace(output / "volumes.csv")
    report_lines = [
        "# MaskLink A6 无损压缩评测", "",
        "全部测试卷已通过独立无损解码。" if complete else "测试仍在运行。以下指标仅按已通过校验的卷计算。", "",
        "| 测试集 | 已验证卷数 | A6 bpv | JPEG XL bpv | A6 码流节省 | A6 压缩比 | A6 编码 / 解码（秒/卷） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {"mrnet": "MRNet 三方向", "mrnet/coronal": "MRNet Coronal", "ct": "MosMedData CT‑3",
              "mrnet/axial": "MRNet Axial", "mrnet/sagittal": "MRNet Sagittal"}
    for key, title in labels.items():
        if key not in summary:
            report_lines.append(f"| {title} | 0 / {total[key]} | — | — | — | — | — |")
            continue
        row = summary[key]
        report_lines.append(f"| {title} | {row['verified_volumes']} / {total[key]} | "
                            f"{row['a6_bpv']:.4f} | {row['jpegxl_bpv']:.4f} | "
                            f"{row['a6_savings_pct_vs_jpegxl']:.2f}% | {row['a6_compression_ratio']:.2f}× | "
                            f"{row['a6_mean_encode_seconds']:.1f} / {row['a6_mean_decode_seconds']:.1f} |")
    report_lines.extend([
        "", "MRNet 病例 0000–1129 用于训练，1130–1249 用于测试。Coronal 为测试病例的冠状面。",
        "MosMedData 的 125 例 CT‑2 用于训练，45 例 CT‑3 用于测试，2 例 CT‑4 留出。", "",
        "两套数据分别随机初始化 MaskLink A6 的神经网络，在各自训练集从头训练 4,200 步。",
        "码率按完整体素码流的总位数除以总体素数计算。A6 权重和解码库开销见 summary.json，源文件头及元数据在计量范围之外。",
        "MRNet 体素原生 8 位，A6 内部以 16 位整型处理并还原为 8 位。CT 按原始 16 位存储值逐体素校验。", "",
    ])
    a6.atomic_data(output / "results.md", "\n".join(report_lines).encode("utf-8"))


def lock_split(archives):
    plan = input_plan(archives)
    sources = {name: {"file": str(path), "bytes": path.stat().st_size} for name, path in ARCHIVES.items()}
    summary = {
        dataset: {
            split: {"cases": len({job["case"] for job in jobs}), "volumes": len(jobs)}
            for split, jobs in splits.items()
        }
        for dataset, splits in plan.items()
    }
    a6.write(OUT / "split.json", {
        "sources": sources,
        "counts": summary,
        "rule": {"mrnet": "0000-1129 train, 1130-1249 test. Coronal is a view of the same 120 cases.",
                 "ct": "CT-2 train, CT-3 test, CT-4 held out."},
        "datasets": plan,
    }, immutable=True)
    return plan


def run():
    presets = init()
    release_hash = a6.digest(a6.RELEASE)
    release = codec_release()
    libraries = sum(item["bytes"] for item in release["libraries"].values())
    shared_bytes = {ds: p["assets"]["calibrator"]["bytes"] + libraries for ds, p in presets.items()}
    output = OUT / "test"
    with ExitStack() as stack:
        archives = {name: stack.enter_context(ZipFile(path)) for name, path in ARCHIVES.items()}
        plan = lock_split(archives)
        mrnet = plan["mrnet"]["test"]
        ct = plan["ct"]["test"]
        if len(mrnet) != 8 * len(ct):
            raise ValueError("Unexpected test cohort sizes")
        jobs = [job for i, ct_job in enumerate(ct)
                for job in [*mrnet[8 * i:8 * (i + 1)], ct_job]]
        jobs.insert(1, jobs.pop(8))
        total = Counter(key for job in jobs
                        for key in (job["dataset"], f"{job['dataset']}/{job['group']}"))
        a6.write(output / "manifest.json", {
            "release": str(a6.RELEASE), "release_sha256": release_hash,
            "initialization": INITIALIZATION, "pretrained_checkpoint": None,
            "calibrators": {key: p["assets"]["calibrator"] for key, p in presets.items()},
            "split_sha256": a6.digest(OUT / "split.json"), "volume_counts": dict(total),
            "model_settings": {name: p["settings"] for name, p in presets.items()},
            "model_config": {name: p["config"] for name, p in presets.items()},
            "input": "Stored voxel values, original MRNet slices and CT z/y/x ordering. CT scaling retained as metadata.",
            "byte_scope": "Complete voxel streams. Source file headers and container metadata excluded.",
            "jobs": jobs,
        }, immutable=True)
        rows = []
        print(f"test starting with {len(jobs)} volumes", flush=True)
        with ProcessPoolExecutor(max_workers=1, initializer=init_decoder) as decoder:
            for job in jobs:
                rows.append(evaluate(job, archives[job["dataset"]], presets, release_hash, decoder))
                summarize(rows, total, shared_bytes, output)
        print(f"Completed {len(rows)}/{len(jobs)} independent lossless checks.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("test")
    commands.add_parser("split")
    decode = commands.add_parser("decode")
    decode.add_argument("path", type=Path)
    decode.add_argument("dataset", choices=PRESETS)
    decode.add_argument("group")
    options = parser.parse_args()
    if options.command == "decode":
        init_decoder()
        print(a6.json.dumps(decode_worker(options.path, options.dataset, options.group)))
    elif options.command == "test":
        run()
    else:
        with ExitStack() as stack:
            archives = {name: stack.enter_context(ZipFile(path)) for name, path in ARCHIVES.items()}
            lock_split(archives)

