"""Encode the official CHAOS CT test split and independently verify each stream."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from csv import DictWriter
from functools import lru_cache
from io import StringIO
from time import perf_counter
from zipfile import ZipFile

from chaos_a6_train import CHECKPOINT_DIR, a6, lock_split, np, trainer
from chaos_ct_data import ARCHIVES, OUTPUT, ROOT, load
from chaos_a6_memory import prepared_for_large
from evaluate_external import codec_release, jpegxl

DATASET, MODE = "chaos-ct", "CT"
PROOFS = ROOT / "work" / "chaos-ct-test"
CHECKPOINT = CHECKPOINT_DIR / "ct-calibrator.pt"
torch = a6.impl.torch


@lru_cache
def preset():
    base = codec_release()["datasets"]["trabit"]
    proof = a6.read(CHECKPOINT.with_suffix(".json"))
    weight = a6.digest(CHECKPOINT)
    if (proof["sha256"] != weight or proof["release_sha256"] != a6.digest(a6.RELEASE)
            or proof["split_sha256"] != a6.digest(OUTPUT / "split.json")
            or proof["pretrained_checkpoint"] is not None or proof["initialization"] != trainer.INITIALIZATION):
        raise ValueError("Checkpoint provenance does not match the CHAOS CT run")
    cfg, settings = deepcopy(base["config"]), deepcopy(base["settings"])
    cfg.update(dataset=DATASET, references=False, arm="chaos-from-scratch")
    settings.update(calibrator=CHECKPOINT.name, calibrator_sha256=weight)
    return {"config": cfg, "settings": settings, "modalities": [MODE],
            "assets": {"calibrator": {"path": str(CHECKPOINT), "sha256": weight, "bytes": CHECKPOINT.stat().st_size}}}


def initialize():
    a6.impl.vc.pilot.initialize()
    preset()


def verify(path, job):
    payload = path.read_bytes()
    if payload[0] not in (0, 1):
        raise ValueError(f"Invalid DICOM pixel representation for {job['case']}")
    start = perf_counter()
    decoded, _ = a6.impl.decode(payload[1:], "cuda", {}, presets={DATASET: preset()}, expected_stream=(DATASET, MODE))
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    decoded = decoded.view("<i2" if payload[0] else "<u2")
    with ZipFile(ARCHIVES["test"]) as archive:
        source = load(archive, job)
    if decoded.shape != source.shape or decoded.dtype != source.dtype or not np.array_equal(decoded, source):
        raise ValueError(f"A6 lossless CT round trip failed for {job['case']}")
    return {"exact": True, "decode_seconds": elapsed, "source_sha256": a6.impl.sha_bytes(source),
            "stream_sha256": a6.impl.sha_bytes(payload)}


def encode(archive, job, path):
    source = load(archive, job)
    signed = source.view("<i2")
    print(f"Encoding case {job['case']} {source.shape} {source.dtype.str}", flush=True)
    spec = preset()
    start = perf_counter()
    predictor = a6.impl.Predictor(spec["config"], MODE, "cuda", {}, signed != 0, spec)
    if source.shape[0] >= 180:
        fit_mode = "blocked-whole-volume"
        with prepared_for_large(signed, predictor, ROOT / "work") as (prepared, fit, fit_seconds):
            payload, ledger, _, _ = a6.impl.encode(signed, predictor, MODE, prepared=prepared, fit_cache=fit)
        ledger["fit_seconds"] = fit_seconds
    else:
        fit_mode = "release"
        payload, ledger, _, _ = a6.impl.encode(signed, predictor, MODE)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    payload = bytes([source.dtype.kind == "i"]) + payload
    a6.atomic_data(path, payload)
    return encoded_record(job, source, payload, elapsed, fit_mode, ledger)


def encoded_record(job, source, payload, elapsed, fit_mode, ledger):
    signed = source.view("<i2")
    baseline = jpegxl(signed)
    return {"case": job["case"], "shape": list(source.shape), "dtype": source.dtype.str,
            "voxels": int(source.size), "a6_bytes": len(payload), "jpegxl_bytes": baseline["bytes"] + 1,
            "a6_encode_seconds": elapsed, "jpegxl": baseline, "ledger": ledger, "fit_mode": fit_mode,
            "source_sha256": a6.impl.sha_bytes(source), "stream_sha256": a6.impl.sha_bytes(payload),
            "checkpoint_sha256": preset()["settings"]["calibrator_sha256"]}


def publish(rows, total):
    count = len(rows)
    voxels = sum(row["voxels"] for row in rows)
    size = sum(row["a6_bytes"] for row in rows)
    jpeg = sum(row["jpegxl_bytes"] for row in rows)
    shared = CHECKPOINT.stat().st_size + sum(item["bytes"] for item in codec_release()["libraries"].values())
    report = {"test_cases": total, "verified_cases": count, "complete": count == total, "voxels": voxels,
              "a6_bytes": size, "jpegxl_bytes": jpeg, "a6_bpv": 8 * size / voxels,
              "a6_bpv_with_shared_assets": 8 * (size + shared) / voxels, "jpegxl_bpv": 8 * jpeg / voxels,
              "savings_vs_jpegxl_pct": 100 * (1 - size / jpeg), "raw_uint16_ratio": 2 * voxels / size,
              "a6_wins": sum(row["a6_bytes"] < row["jpegxl_bytes"] for row in rows), "shared_bytes": shared,
              "checkpoint_sha256": a6.digest(CHECKPOINT), "release_sha256": a6.digest(a6.RELEASE),
              "rows": rows}
    a6.write(OUTPUT / "summary.json", report)
    columns = ("case", "dtype", "voxels", "a6_bytes", "jpegxl_bytes", "a6_bpv", "jpegxl_bpv",
               "a6_encode_seconds", "decode_seconds", "exact", "source_sha256", "stream_sha256")
    with StringIO(newline="") as stream:
        writer = DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in columns})
        a6.atomic_data(OUTPUT / "test-volumes.csv", stream.getvalue().encode("utf-8-sig"))
    state = "评测完成" if report["complete"] else "评测进行中。表中码率按已验证病例计算"
    markdown = [
        "# CHAOS v1.03 CT 的 MaskLink A6 无损压缩评测", "",
        f"{state}。已逐体素验证 {count}/{total} 例官方测试 CT。", "",
        "| 病例 | 体素数 | A6（bpv） | 含共享资源的 A6（bpv） | JPEG XL（bpv） | 对原始 16 位体素压缩比 |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {count}/{total} | {voxels:,} | {report['a6_bpv']:.5f} | {report['a6_bpv_with_shared_assets']:.5f} | "
        f"{report['jpegxl_bpv']:.5f} | {report['raw_uint16_ratio']:.2f}× |", "",
        f"A6 相对逐切片无损 JPEG XL 的码流节省为 {report['savings_vs_jpegxl_pct']:+.2f}%，逐卷胜出 {report['a6_wins']}/{count} 例。", "",
        "使用官方训练集的 20 例 CT，以随机种子 42 从头训练 A6 校正网络 4,200 步。"
        "每步取 20 个补丁，每卷每层预抽取 64 个补丁。按固定末步冻结权重。MRI 和肝脏标注均未进入实验。", "",
        "按 DICOM InstanceNumber 组装完整体积，保留原始 16 位存储值。"
        "两种码流均计入记录 DICOM 有符号性的 1 个字节。A6 按整卷独立编码，JPEG XL 按切片无损编码。"
        "DICOM 文件头及其他元数据单独保留。码率按实际码流总位数除以总体素数计算。"
        "共享开销一次计入 CT 专属权重及发布版两个原生库。", "",
        "A6 在独立进程中从实体码流解码，与官方归档重新加载的原始体素逐个比较，并记录 SHA-256。", "",
        f"权重 SHA-256 为 {report['checkpoint_sha256']}。", "",
    ]
    if any(row.get("fit_mode") == "blocked-whole-volume" for row in rows):
        markdown += ["对至少 180 层的 CT 卷，将特征暂存磁盘，并按块累加 A6 的整卷 Huber 拟合矩阵。", ""]
    if resumed := [str(row["case"]) for row in rows if row["a6_encode_seconds"] is None]:
        markdown += [f"病例 {', '.join(resumed)} 从已写完的码流继续核验，编码耗时留空。", ""]
    a6.atomic_data(OUTPUT / "results.md", "\n".join(markdown).encode("utf-8"))


def finalize(job, result, future, proof, rows, total):
    verify_result = future.result()
    if any(verify_result[key] != result[key] for key in ("source_sha256", "stream_sha256")):
        raise ValueError(f"Independent proof hash mismatch for {job['case']}")
    row = {**result, **verify_result}
    for key in ("a6", "jpegxl"):
        row[f"{key}_bpv"] = 8 * row[f"{key}_bytes"] / row["voxels"]
    a6.write(proof, row)
    rows.append(row)
    publish(rows, total)
    duration = "unrecorded" if row["a6_encode_seconds"] is None else f"{row['a6_encode_seconds']:.1f}s"
    print(f"Verified {len(rows)}/{total} case={job['case']} A6={row['a6_bpv']:.5f} "
          f"JPEG XL={row['jpegxl_bpv']:.5f} encode={duration} "
          f"decode={row['decode_seconds']:.1f}s", flush=True)


def main():
    plan, _ = lock_split()
    testing = plan["test"]
    initialize()
    rows = []
    pending = None
    with (ZipFile(ARCHIVES["test"]) as archive,
          ProcessPoolExecutor(1, initializer=initialize) as decoder,
          ThreadPoolExecutor(1) as publisher):
        for job in testing:
            proof = PROOFS / f"ct-{job['case']:02}.json"
            path = proof.with_suffix(".a6")
            encoded = proof.with_suffix(".encoded.json")
            if proof.exists():
                row = a6.read(proof)
                if (row["case"] != job["case"] or not row["exact"] or row["checkpoint_sha256"] != a6.digest(CHECKPOINT)
                        or row["a6_bytes"] != path.stat().st_size or row["stream_sha256"] != a6.digest(path)):
                    raise ValueError(f"Cached proof differs for {job['case']}")
                if pending:
                    pending.result()
                    pending = None
                rows.append(row)
                continue
            if encoded.exists():
                result = a6.read(encoded)
                if (result["case"] != job["case"] or result["checkpoint_sha256"] != a6.digest(CHECKPOINT)
                        or result["a6_bytes"] != path.stat().st_size or result["stream_sha256"] != a6.digest(path)):
                    raise ValueError(f"Cached stream differs for {job['case']}")
            else:
                if path.exists():
                    print(f"Resuming completed bitstream for case {job['case']}", flush=True)
                    result = encoded_record(job, load(archive, job), path.read_bytes(), None, "reused-stream", None)
                else:
                    result = encode(archive, job, path)
                a6.write(encoded, result)
            if pending:
                pending.result()
            verification = decoder.submit(verify, path, job)
            pending = publisher.submit(finalize, job, result, verification, proof, rows, len(testing))
        if pending:
            pending.result()
    if len(rows) != len(testing):
        raise ValueError("Incomplete CHAOS CT evaluation")
    publish(rows, len(testing))


if __name__ == "__main__":
    main()
