"""Final comparison of signed residual representations on the frozen development volumes."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys

import imagecodecs

from replay_entropy import (
    OUT as ENTROPY, a6, capture_dir, codec, decode_selected, hash_array, jobs, make_prefix,
    np, original, original_packets, profile, read_frames,
)
from evaluate_external import codec_release

HERE = Path(__file__).resolve().parent
OUT = ENTROPY / "residual-representation"
WORK = HERE / "residual-representation"
CHOICES = {"mrnet": "P5-Magnitude-History", "ct": "E1"}
LABELS = {"R0": "冻结基线", "R1": "整数残差 + ZigZag–Rice",
          "R2": "直接残差零值、符号及幅度算术编码",
          "R3": "直接残差条件离散直方图", "R4": "残差图 + JPEG XL"}


def frame_grid(mask, settings):
    depth, height, width = mask.shape
    for level, _, _, positions in codec.vc.flat._layout((height, width), settings["levels"])[1]:
        step = 1 << level
        indices = tuple(positions.T)
        for z in codec.vc.slice_order(depth, settings["spacing"]):
            active = mask[z, ::step, ::step][indices]
            if np.any(active):
                yield z, tuple(positions[active].T * step)


def read_mask(body, shape):
    if not body.startswith(codec.MAGIC):
        raise ValueError("Unexpected baseline stream magic")
    reader = codec.Reader(body[len(codec.MAGIC):])
    return codec.mask_unpack(bytes(reader.packet()), shape)


def r4_payload(cube):
    low = int(cube.min())
    high = int(cube.max())
    bits = 8 if high - low < 256 else 16
    dtype = np.uint8 if bits == 8 else np.uint16
    packets = [imagecodecs.jpegxl_encode((plane.astype("i4") - low).astype(dtype),
                                         lossless=True, bitspersample=bits, numthreads=1)
               for plane in cube]
    return {"offset": low, "bits": bits, "mode": "R4"}, b"".join(codec.PACK(p) for p in packets), sum(map(len, packets))


class DirectRange:
    """Encode signed residual values using the existing range coder with center zero."""
    def __init__(self, settings):
        self.state = codec.vc.AdaptiveRange(settings)

    def encode(self, delta, k, detail):
        return self.state.frame(delta, np.zeros(len(delta), dtype="i4"), k, detail)

    def frame(self, signed, static, k, detail, payload=None):
        zeros = np.zeros(len(static), dtype="i4")
        delta = self.state.frame(zeros, zeros, k, detail, payload)
        return (delta + static).astype("<i2").astype("i4") - static

    def close(self):
        self.state.close()


class ResidualImage:
    def __init__(self, recipe, body, jpegxl, settings):
        top = codec.Reader(body[len(codec.MAGIC):])
        top.packet()
        top.packet()
        header = codec.Reader(codec.unwrap_brotli(top.b[top.at:]))
        shape = tuple(json.loads(bytes(header.packet()))["shape"])
        reader = codec.Reader(jpegxl)
        dtype = np.dtype("u1" if recipe["bits"] == 8 else "<u2")
        mask = read_mask(body, shape)
        cube = np.empty(shape, dtype="<i2")
        for plane in cube:
            image = imagecodecs.jpegxl_decode(bytes(reader.packet()), numthreads=1)
            if image.dtype != dtype or image.shape != plane.shape:
                raise ValueError("Residual JPEG XL packet geometry differs")
            values = image.astype("i4") + recipe["offset"]
            if values.min() < -32768 or values.max() > 32767:
                raise ValueError("Residual JPEG XL values exceed int16")
            plane[:] = values
        if reader.at != len(reader.b):
            raise ValueError("Residual JPEG XL includes unconsumed bytes")
        self.cube = cube
        self.schedule = frame_grid(mask, settings)

    def frame(self, signed, static, k, detail, payload=None):
        if payload is None or len(payload):
            raise ValueError("Invalid image residual frame marker")
        z, pos = next(self.schedule)
        delta = self.cube[z][pos].astype("i4")
        if len(delta) != len(static):
            raise ValueError("Residual JPEG XL frame differs from polyphase positions")
        return (delta + static).astype("<i2").astype("i4") - static


def wrap_body(prefix, parts, frames, packets):
    inner = b"".join([*parts, *(codec.PACK(data)
                               for (hint, _), packet in zip(frames, packets, strict=True)
                               for data in (hint, packet))])
    return prefix + imagecodecs.brotli_encode(inner, level=11)


def generate(job, selection):
    root = capture_dir(job)
    capture = a6.read(root / "capture.json")
    old = original(job)
    if sha256(old).hexdigest() != capture["stream_sha256"]:
        raise ValueError("Frozen baseline differs from residual capture")
    domain = job["dataset"]
    chosen = selection[domain]["recipe"]
    preset = profile(job["arm"])
    prefix, parts, frames, side = original_packets(old, len(capture["frames"]))
    shape = tuple(capture["source_shape"])
    cube = np.zeros(shape, dtype="<i2")
    grid = frame_grid(read_mask(old, shape), preset["settings"])
    entropy_settings = {**preset["settings"]["entropy"], **chosen.get("entropy", {})}
    direct = DirectRange(entropy_settings)
    r2 = []
    try:
        for (delta, _, k, detail), (z, pos) in zip(read_frames(root, capture["frames"]), grid, strict=True):
            if len(pos[0]) != len(delta):
                raise ValueError("Encoded frame does not match geometry of fixed physical residuals")
            cube[z][pos] = delta
            r2.append(direct.encode(delta, k, detail))
    finally:
        direct.close()
    recipe2 = {"mode":"R2", "entropy":chosen.get("entropy", {})}
    recipe4, jxl, jxl_raw = r4_payload(cube)
    streams = {
        "R0": (root / (CHOICES[domain] + ".stream")).read_bytes(),
        "R1": (root / "E1.stream").read_bytes(),
        "R2": make_prefix(recipe2) + wrap_body(prefix, parts, frames, r2),
        "R3": (root / "E2.stream").read_bytes(),
        "R4": make_prefix(recipe4) + codec.PACK(jxl) + wrap_body(prefix, parts, frames, [b""] * len(frames)),
    }
    frozen = selection[domain]["development_proofs"]
    if sha256(streams["R0"]).hexdigest() not in frozen:
        raise ValueError("R0 stream differs from frozen development proof")
    if domain == "ct" and streams["R0"] != streams["R1"]:
        raise ValueError("CT R1 must be byte-identical to frozen E1")
    directory = WORK / f'{domain}-{job["case"]}'
    directory.mkdir(parents=True, exist_ok=True)
    for mode in ("R2", "R4"):
        a6.atomic_data(directory / (mode + ".stream"), streams[mode])
    return streams, {"sides":side, "r4_jxl_payload_bytes": jxl_raw,
                     "r4_jxl_length_prefix_bytes":len(jxl) - jxl_raw,
                     "r4_encoded_bits_per_sample":recipe4["bits"],
                     "r4_signed_offset":recipe4["offset"]}


def independent(job, expected, shape, modes=("R2", "R3", "R4")):
    directory = WORK / f'{job["dataset"]}-{job["case"]}'
    preset = profile(job["arm"])
    domain = job["dataset"]
    results = {}
    for mode in modes:
        prior = {"R1": "E1.stream", "R3": "E2.stream"}.get(mode)
        path = capture_dir(job) / prior if prior else directory / (mode + ".stream")
        stream = path.read_bytes()
        if prior:
            results[mode] = decode_selected(job, stream, expected)
            continue
        if stream[:8] != b"MLER0001":
            raise ValueError("Invalid experiment stream")
        reader = codec.Reader(stream[8:])
        recipe = json.loads(bytes(reader.packet()))
        if recipe["mode"] != mode:
            raise ValueError("Residual representation does not match mode")
        jxl = bytes(reader.packet()) if mode == "R4" else None
        body = bytes(reader.b[reader.at:])
        old = codec.entropy_state

        @contextmanager
        def entropy(cfg, settings, measure=False):
            if mode == "R4":
                state = ResidualImage(recipe, body, jxl, settings)
                yield state
                if next(state.schedule, None) is not None:
                    raise ValueError("Some residual image positions were never decoded")
            else:
                state = DirectRange({**settings["entropy"], **recipe["entropy"]})
                try:
                    yield state
                finally:
                    state.close()

        try:
            codec.entropy_state = entropy
            reconstructed, _ = codec.decode(body, "cuda", {}, presets={domain:preset},
                                              expected_stream=(domain, job["group"]))
        finally:
            codec.entropy_state = old
        if domain == "mrnet":
            if reconstructed.min() < 0 or reconstructed.max() > 255:
                raise ValueError("Reconstruction does not preserve uint8")
            reconstructed = reconstructed.astype("u1")
        checksum = hash_array(reconstructed)
        if tuple(reconstructed.shape) != tuple(shape) or checksum != expected:
            raise ValueError(f"{mode} differs from original voxels in {job['case']}")
        results[mode] = {"exact": True, "voxel_sha256":checksum,
                         "sha256":sha256(stream).hexdigest(), "bytes":len(stream)}
    return results


def write_report(results, manifest):
    stats = {}
    for domain in CHOICES:
        rows = [row for row in results if row["dataset"] == domain]
        if not rows:
            continue
        total_voxels = sum(r["voxels"] for r in rows)
        base = sum(r["streams"]["R0"]["bytes"] for r in rows)
        jpeg = sum(r["jpegxl_bytes"] for r in rows)
        stats[domain] = {}
        for mode in LABELS:
            size = sum(r["streams"][mode]["bytes"] for r in rows)
            resources = manifest["shared_resources"][domain][mode]
            stats[domain][mode] = {"bytes":size, "count":len(rows), "bpv":8*size/total_voxels,
                                  "package_bytes":size+resources, "package_bpv":8*(size+resources)/total_voxels,
                                  "saving_vs_r0_pct":100*(1-size/base), "excess_vs_jpegxl_pct":100*(size/jpeg - 1)}
        stats[domain]["jpegxl_bpv"] = 8*jpeg/total_voxels
    complete = len(results) == len(manifest["jobs"])
    a6.write(OUT / "summary.json", {"complete":complete, "stats":stats, "volumes":results})
    lines = ["# LazyCodec 最后一轮残差表示消融", "",
             "MRNet Coronal 和 MosMedData CT‑2 各使用此前锁定的两例开发卷。每种码流保留同卷的支撑、粗层、统计系数和舍入信息。"
             "R1 和 R3 沿用上轮已冻结的 E1 和 E2 实现。CT 的 R1 与 R0 是同一码流。", "",
             "| 数据域 | 模式 | 基于同卷的样本数 | 物理码率 | 含共享资源码率 | 相对 R0 节省 | 相对原图 JPEG XL 大小差 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for domain, data in stats.items():
        for mode in LABELS:
            row = data[mode]
            lines.append(f"| {domain} | {mode} {LABELS[mode]} | {row['count']}/2 | {row['bpv']:.5f} | {row['package_bpv']:.5f} | "
                         f"{row['saving_vs_r0_pct']:+.2f}% | {row['excess_vs_jpegxl_pct']:+.2f}% |")
        lines.append(f"| {domain} | 原图 JPEG XL |  | {data['jpegxl_bpv']:.5f} | — | — | 0% |")
    lines += ["", "单位是位/体素。R4 将有符号 16 位环绕残差放回原体素坐标，用可逆平移映射为 8 或 16 位无符号样本，再逐层编码。"
              "粗层与跳过的位置在残差图填零，按原空间支撑与多尺度顺序读取残差。模式、偏移、JPEG XL 包长和残差图均按实际文件计费。", "",
              "含共享资源列按数据域计入相同的神经权重与冻结版原生库，一次性附加 R3 的实验直方图库。"
              "运行环境包含 JPEG XL 解码器，R4 与原图 JPEG XL 使用同一实现。", ""]
    if complete:
        lines += ["全部候选在独立进程逐体素复核。R0 沿用冻结证明，MRNet R1 沿用上一轮残差级往返校验。", ""]
    a6.atomic_data(OUT / "results.md", "\n".join(lines).encode("utf-8"))


def run():
    from replay_entropy import DLL
    selection = a6.read(ENTROPY / "frozen-candidates.json")
    dev = jobs("development")
    original_jpeg = a6.read(ENTROPY.parent / "masklink-a6-diagnostics" / "jpegxl-and-spatial.json")["jpegxl"]
    native = sum(x["bytes"] for x in codec_release()["libraries"].values())
    shared = {}
    for domain in CHOICES:
        arm = next(job["arm"] for job in dev if job["dataset"] == domain)
        assets = sum(x["bytes"] for x in profile(arm)["assets"].values())
        shared[domain] = {mode:native + assets + (DLL.stat().st_size if mode == "R3" else 0) for mode in LABELS}
    manifest = {"jobs":dev, "frozen_candidates_sha256":a6.digest(ENTROPY / "frozen-candidates.json"),
                "shared_resources":shared, "stop_thresholds_pct":[1,3]}
    a6.write(OUT / "manifest.json", manifest, immutable=True)
    results = []
    with ProcessPoolExecutor(max_workers=1, initializer=a6.impl.vc.pilot.initialize) as worker:
        for job in dev:
            proof = WORK / f'{job["dataset"]}-{job["case"]}' / "proof.json"
            if proof.exists():
                results.append(a6.read(proof))
                write_report(results, manifest)
                continue
            print("repacking", job["dataset"], job["case"], flush=True)
            streams, side = generate(job, selection)
            cap = a6.read(capture_dir(job) / "capture.json")
            print("physical sizes", {mode:len(value) for mode,value in streams.items()}, flush=True)
            checks = worker.submit(independent, job, cap["voxel_sha256"], cap["source_shape"]).result()
            for mode, verified in checks.items():
                if verified["sha256"] != sha256(streams[mode]).hexdigest():
                    raise ValueError("Independent proof refers to a different stream")
            jpeg = original_jpeg[job["member"]]
            if not jpeg["exact"]:
                raise ValueError("Original JPEG XL roundtrip proof missing")
            result = {"dataset":job["dataset"], "case":job["case"], "voxels":int(np.prod(cap["source_shape"])),
                      "jpegxl_bytes":jpeg["bytes"], "side_information":side, "independent":checks,
                      "streams":{key:{"bytes":len(value), "sha256":sha256(value).hexdigest()}
                                 for key,value in streams.items()}}
            a6.write(proof, result)
            results.append(result)
            write_report(results, manifest)
            print("independently decoded", job["dataset"], job["case"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "recheck":
        a6.impl.vc.pilot.initialize()
        for job in jobs("development"):
            domain, case = job["dataset"], job["case"]
            cap = a6.read(capture_dir(job) / "capture.json")
            modes = ("R1", "R4") if domain == "mrnet" else ("R4",)
            proofs = independent(job, cap["voxel_sha256"], cap["source_shape"], modes)
            a6.write(WORK / f"{domain}-{case}" / "recheck.json", proofs)
            print("stream-only reconstruction", domain, case, *proofs, flush=True)
    else:
        run()

