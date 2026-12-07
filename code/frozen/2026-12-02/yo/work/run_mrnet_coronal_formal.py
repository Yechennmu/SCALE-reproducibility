"""Run the frozen MRNet Coronal codec on the original 120-case test split."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from csv import DictWriter
from io import StringIO
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

from evaluate_external import ARCHIVES, OUT as SPLIT_ROOT, jpegxl, jpegxl_decode, load_volume
from mrnet_refinement import MODES, a6, decode, encode, hash_array, np
from mrnet_uint8 import profile

WORK = Path(__file__).resolve().parent
SCRATCH = WORK / "mrnet-coronal-formal"
OUT = WORK.parent / "outputs" / SCRATCH.name
MODE = "scale-mask"
TARGET_BPV = 3.461


def initialize():
    a6.impl.vc.pilot.initialize()


def load_case(job):
    with ZipFile(ARCHIVES["mrnet"]) as archive:
        return load_volume(archive, job)[0]


def encode_case(job):
    case = job["case"]
    folder = SCRATCH / case
    source = load_case(job)
    start = perf_counter()
    data = encode(source, MODES.index(MODE))
    encode_seconds = perf_counter() - start
    a6.atomic_data(folder / "selected.stream", data)
    jpeg = jpegxl(source, save_path=folder / "jpegxl.stream")
    record = {
        "case": case, "voxels": int(source.size), "shape": list(source.shape),
        "source_sha256": hash_array(source), "selected_bytes": len(data),
        "selected_sha256": a6.digest(folder / "selected.stream"),
        "jpegxl_bytes": jpeg["bytes"], "jpegxl_sha256": jpeg["stream_sha256"],
        "encode_seconds": encode_seconds, "jpegxl_encode_seconds": jpeg["encode_seconds"],
    }
    a6.write(folder / "encoding.json", record)
    return record


def verify_case(job, record):
    case = job["case"]
    folder = SCRATCH / case
    source = load_case(job)
    if record["case"] != case or record["source_sha256"] != hash_array(source):
        raise ValueError(f"Source identity mismatch for {case}")
    for name, decoder in (("selected", decode), ("jpegxl", jpegxl_decode)):
        path = folder / f"{name}.stream"
        if path.stat().st_size != record[f"{name}_bytes"] or a6.digest(path) != record[f"{name}_sha256"]:
            raise ValueError(f"Stream identity mismatch for {case} {name}")
        start = perf_counter()
        restored = decoder(path.read_bytes())
        metric = "decode_seconds" if name == "selected" else "jpegxl_decode_seconds"
        record[metric] = perf_counter() - start
        if restored.dtype != source.dtype or not np.array_equal(restored, source):
            raise ValueError(f"Voxel mismatch for {case} {name}")
    record["exact"] = True
    a6.write(folder / "proof.json", record)
    return record


def cached_proof(job):
    folder = SCRATCH / job["case"]
    proof = folder / "proof.json"
    if not proof.is_file():
        return None
    row = a6.read(proof)
    for name in ("selected", "jpegxl"):
        path = folder / f"{name}.stream"
        if path.stat().st_size != row[f"{name}_bytes"] or a6.digest(path) != row[f"{name}_sha256"]:
            raise ValueError(f"Cached stream differs for {job['case']} {name}")
    if row["case"] != job["case"] or not row["exact"]:
        raise ValueError(f"Incomplete proof for {job['case']}")
    return row


def summarize(rows, shared):
    voxels = sum(row["voxels"] for row in rows)
    selected = sum(row["selected_bytes"] for row in rows)
    jpeg = sum(row["jpegxl_bytes"] for row in rows)
    bpv = 8 * selected / voxels
    return {
        "verified": len(rows), "target": 120, "voxels": voxels,
        "selected_bytes": selected, "jpegxl_bytes": jpeg,
        "selected_bpv": bpv, "jpegxl_bpv": 8 * jpeg / voxels,
        "gap_bpv": 8 * (selected - jpeg) / voxels,
        "relative_to_jpegxl_pct": 100 * (selected / jpeg - 1),
        "wins_jpegxl": sum(row["selected_bytes"] < row["jpegxl_bytes"] for row in rows),
        "ties_jpegxl": sum(row["selected_bytes"] == row["jpegxl_bytes"] for row in rows),
        "target_bpv": TARGET_BPV,
        "target_hits": sum(8000 * row["selected_bytes"] <= 3461 * row["voxels"] for row in rows),
        "reduction_to_target_pct": max(0, 100 * (1 - TARGET_BPV / bpv)),
        "shared_bytes": shared, "amortized_selected_bpv": 8 * (selected + shared) / voxels,
        "median_case_bpv": median(8 * row["selected_bytes"] / row["voxels"] for row in rows),
    }


def finish(rows, manifest):
    rows = sorted(rows, key=lambda row: row["case"])
    if [row["case"] for row in rows] != [job["case"] for job in manifest["cases"]]:
        raise ValueError("Final proofs do not cover the frozen test split")
    summary = summarize(rows, manifest["shared_bytes"])
    fields = ["case", "voxels", "depth", "selected_bytes", "jpegxl_bytes", "selected_bpv",
              "jpegxl_bpv", "delta_bpv", "selected_sha256", "jpegxl_sha256", "source_sha256",
              "exact", "encode_seconds", "decode_seconds", "jpegxl_encode_seconds", "jpegxl_decode_seconds"]
    buffer = StringIO(newline="")
    writer = DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(row, depth=row["shape"][0], selected_bpv=8*row["selected_bytes"]/row["voxels"],
                             jpegxl_bpv=8*row["jpegxl_bytes"]/row["voxels"],
                             delta_bpv=8*(row["selected_bytes"]-row["jpegxl_bytes"])/row["voxels"]))
    out = OUT / "volumes.csv"
    a6.atomic_data(out, buffer.getvalue().encode("utf8"))
    losses = 120 - summary["wins_jpegxl"] - summary["ties_jpegxl"]
    lines = [
        "# MRNet Coronal 120 卷无损压缩正式评测", "",
        "采用冻结的 A6 M0 权重和固定先补行后补列方案，启用纹理残差尺度与前景掩码重排。",
        "测试病例为 1130–1249 的 Coronal 卷。此前曾在这批病例上启动原 A6 和 P5 的部分评测。", "",
        "| 方法 | 文件字节合计 | 完整码率（bpv） | 逐体素无损 |",
        "|---|---:|---:|---:|",
        f"| LazyCodec | {summary['selected_bytes']:,} | {summary['selected_bpv']:.6f} | 120/120 |",
        f"| JPEG XL | {summary['jpegxl_bytes']:,} | {summary['jpegxl_bpv']:.6f} | 120/120 |", "",
        f"LazyCodec 减 JPEG XL 为 {summary['gap_bpv']:+.6f} bpv（{summary['relative_to_jpegxl_pct']:+.2f}%）。"
        f"逐卷比较为 {summary['wins_jpegxl']} 胜、{summary['ties_jpegxl']} 平、{losses} 负，"
        f"有 {summary['target_hits']}/120 卷达到 3.461 bpv。全组达到目标还需降低 {summary['reduction_to_target_pct']:.2f}%。", "",
        f"总计 {summary['voxels']:,} 个体素。码率按 8 倍文件总字节数除以总体素数计算，包含卷内侧信息。"
        f"按既有口径一次计入 {manifest['shared_bytes']:,} 字节共享权重和原生库后，LazyCodec 为 "
        f"{summary['amortized_selected_bpv']:.6f} bpv。Python、CUDA 和通用运行环境另计。", "",
        "JPEG XL 使用原始 uint8 切片的无损编码，计入卷头和每帧长度字段。独立于编码的进程从两个物理码流解码，"
        "直接与归档中的原始数组逐体素比较。逐卷码率、运行时间及 SHA-256 见 volumes.csv。运行时间来自并行环境。", "",
    ]
    a6.atomic_data(OUT / "results.md", "\n".join(lines).encode("utf8"))
    a6.write(OUT / "summary.json", summary)
    return summary


def run(encoders, decoders):
    split = SPLIT_ROOT / "split.json"
    cases = [job for job in a6.read(split)["datasets"]["mrnet"]["test"] if job["group"] == "coronal"]
    expected = [f"{case:04d}" for case in range(1130, 1250)]
    if [job["case"] for job in cases] != expected:
        raise ValueError("MRNet Coronal split differs")
    with ZipFile(ARCHIVES["mrnet"]) as archive:
        for job in cases:
            member = archive.getinfo(job["member"])
            if f"{member.CRC:08x}" != job["crc32"] or member.file_size != job["file_bytes"]:
                raise ValueError(f"Archive identity differs for {job['case']}")
    assets = a6.read(OUT.parent / "mrnet-coronal-refinement" / "summary.json")
    files = ("mrnet_refinement.py", "mrnet_lattice.py", "mrnet_texture_scale.py",
             "mrnet_mask_order.py", "mrnet_uint8.py", "mrnet_cdf_fit.py",
             "mrnet-uint8/mrnet_ans.dll", "mrnet-lattice/mrnet_lattice.dll")
    manifest = {
        "dataset": "MRNet Coronal", "mode": MODE, "split_sha256": a6.digest(split),
        "checkpoint": profile("M0")["assets"]["calibrator"], "cases": cases,
        "codec_sha256": {name: a6.digest(WORK / name) for name in files},
        "shared_bytes": assets["shared_bytes"],
    }
    a6.write(OUT / "manifest.json", manifest, immutable=True)
    complete = [row for job in cases if (row := cached_proof(job)) is not None]
    verified = {row["case"] for row in complete}
    queue = [job for job in cases if job["case"] not in verified]
    encode_futures, verify_futures, failures = {}, {}, []
    print(f"MRNet Coronal {len(complete)}/120 verified, {len(queue)} pending", flush=True)
    with ProcessPoolExecutor(encoders, initializer=initialize) as encoder, \
            ProcessPoolExecutor(decoders, initializer=initialize) as verifier:
        while queue or encode_futures or verify_futures:
            while queue and len(encode_futures) < encoders and len(verify_futures) < decoders * 2:
                job = queue.pop(0)
                journal = SCRATCH / job["case"] / "encoding.json"
                if journal.is_file():
                    verify_futures[verifier.submit(verify_case, job, a6.read(journal))] = job
                    continue
                encode_futures[encoder.submit(encode_case, job)] = job
            done, _ = wait([*encode_futures, *verify_futures], return_when=FIRST_COMPLETED)
            for future in done:
                encoding = future in encode_futures
                pending = encode_futures if encoding else verify_futures
                job = pending.pop(future)
                try:
                    row = future.result()
                except Exception as error:
                    failures.append(job["case"])
                    print(f"FAILED {job['case']} {'encode' if encoding else 'verify'} {error!r}", flush=True)
                    continue
                if encoding:
                    verify_futures[verifier.submit(verify_case, job, row)] = job
                else:
                    complete.append(row)
                    progress = summarize(complete, manifest["shared_bytes"])
                    a6.write(SCRATCH / "progress.json", progress)
                    print(f"Verified {len(complete):3}/120 {job['case']} "
                          f"{progress['selected_bpv']:.5f} vs {progress['jpegxl_bpv']:.5f} bpv", flush=True)
    if failures:
        raise RuntimeError(f"Cases need retry: {', '.join(failures)}")
    print(finish(complete, manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoders", type=int, default=4)
    parser.add_argument("--decoders", type=int, default=2)
    args = parser.parse_args()
    run(args.encoders, args.decoders)
