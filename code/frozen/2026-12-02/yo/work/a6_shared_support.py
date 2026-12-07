"""Measure case-level mask sharing with the release A6 intensity and entropy models."""
import argparse
from collections import defaultdict
import csv
from io import StringIO
import json
import struct
from concurrent.futures import ThreadPoolExecutor

from a6_single_sequence import OUT as SINGLE, SERIES, a6, jobs, np, pilot

OUT = SINGLE.parent / "a6-shared-support"
MAGIC = b"A6UNION1"
U32 = struct.Struct("<I")
COUNT = np.array([n.bit_count() for n in range(256)], dtype="u1")


def packet(b):
    return U32.pack(len(b)) + b


def unpack(bundle):
    if not bundle.startswith(MAGIC):
        raise ValueError("Invalid A6 union container")
    view = memoryview(bundle)
    at = len(MAGIC)

    def next_packet():
        nonlocal at
        n, = U32.unpack_from(view, at)
        at += U32.size
        if at+n > len(view):
            raise ValueError("Truncated A6 union container")
        out = bytes(view[at:at+n])
        at += n
        return out

    prefix = a6.impl.MAGIC + packet(next_packet())
    while at < len(view):
        yield prefix + next_packet()


def stream_path(j):
    return pilot.folder(j)/(j["modality"]+".stream")


def split_stream(data):
    if not data.startswith(a6.impl.MAGIC):
        raise ValueError("Invalid A6 stream")
    at = len(a6.impl.MAGIC)
    size, = U32.unpack_from(data, at)
    at += U32.size
    return data[at:at+size], data[at+size:]


def groups():
    cases = defaultdict(dict)
    for j in jobs():
        cases[j["dataset"],j["case"]][j["modality"]] = j
    return [[group[m] for m in SERIES[ds]] for (ds,case),group in cases.items()]


def measure(group, recode=False):
    ds,case,_ = pilot.volume_id(group[0])
    proofs = [a6.read(pilot.proof_path(j)) for j in group]
    shapes = [tuple(p["shape"]) for p in proofs]
    sizes = [p["bytes"] for p in proofs]
    masks, raws = [], []
    for j,p in zip(group,proofs):
        with stream_path(j).open("rb") as f:
            assert f.read(8)==a6.impl.MAGIC and stream_path(j).stat().st_size==p["bytes"]
            n, = U32.unpack(f.read(4))
            b = f.read(n)
        assert n==len(b)==p["ledger"]["mask_bytes"]
        masks.append(b)
        raw = a6.impl.zstd.ZstdDecompressor().decompress(b)
        assert len(raw)==(j["voxels"]+7)//8
        raws.append(np.frombuffer(raw,dtype="u1"))
    row = dict(dataset=ds,case=case,volumes=len(group),voxels=sum(j["voxels"] for j in group),
               independent_bytes=sum(sizes), independent_mask_bytes=sum(map(len,masks))+4*len(masks),
               equal_masks=None, shared_mask_bytes=None, added_positions=None,
               fixed_payload_saving=None, measured_shared_bytes=None, verification="")
    if len(set(shapes))>1:
        row.update(verification="separate grids")
        return row
    union = np.bitwise_or.reduce(raws)
    equal = [np.array_equal(union,r) for r in raws]
    union_bytes = a6.impl.zstd.ZstdCompressor(level=9).compress(union)
    components = row["volumes"]
    # MAGIC + one length-prefixed union + one length-prefixed tail per volume.
    # Each tail omits the standalone magic and its original length-prefixed mask.
    baseline_tails = sum(sizes)-8*components-row["independent_mask_bytes"]
    fixed_size = 8+4+len(union_bytes)+4*components+baseline_tails
    row.update(equal_masks=all(equal), shared_mask_bytes=len(union_bytes)+4,
               added_positions=sum(int(COUNT[np.bitwise_xor(union,r)].sum()) for r in raws),
               fixed_payload_saving=sum(sizes)-fixed_size)
    if not (all(equal) or recode):
        return row
    folder = OUT/ds
    folder.mkdir(parents=True,exist_ok=True)
    package = folder/(case+".a6union")
    shape = shapes[0]
    union_mask = np.unpackbits(union,bitorder="little",count=int(np.prod(shape))).reshape(shape).astype(bool)
    bundle = bytearray(MAGIC+packet(union_bytes))
    for j,p,match in zip(group,proofs,equal):
        if match:
            data = stream_path(j).read_bytes()
            assert a6.impl.sha_bytes(data)==p["stream_sha256"]
        else:
            v = pilot.load(j)
            assert a6.impl.sha_bytes(v)==j["sha256"]
            preset = a6.presets()[ds]
            net = a6.impl.Predictor(preset["config"],j["modality"],"cuda",{},union_mask,preset=preset)
            data,_,_,_ = a6.impl.encode(v,net,j["modality"])
        mask,tail = split_stream(data)
        assert mask==union_bytes
        bundle.extend(packet(tail))
    a6.atomic_data(package,bundle)
    restored = list(unpack(package.read_bytes()))
    assert len(restored)==components
    for j,data,p,match in zip(group,restored,proofs,equal):
        if match:
            assert a6.impl.sha_bytes(data)==p["stream_sha256"] and p["exact"] and p["decode"]["sha256"]==j["sha256"]
        else:
            v = a6.decode_volume(data,expected=(ds,j["modality"]))
            assert v.shape==shape and v.dtype.str==p["dtype"] and a6.impl.sha_bytes(v)==j["sha256"]
    row.update(measured_shared_bytes=package.stat().st_size,
               verification="byte-identical to verified A6" if all(equal) else "verified reconstructed volumes")
    if all(equal):
        assert row["measured_shared_bytes"]==fixed_size
    return row


def write_csv(path, rows):
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    a6.atomic_data(path,buf.getvalue().encode("utf8"))


def report(rows, examples):
    lines = ["# A6 单序列与病例共享掩码", "",
             "两组均使用发布版 A6 的固定权重。强度预测在每个序列内运行。共享组按原始存储网格逐体素取各序列非零支撑的并集，每病例只写一份二值掩码。病例文件含每个序列的恢复载荷和必要包头。码率等于完整文件总比特数除以所有参与序列的总体素数。", "",
             "## 已验证的完整病例文件", "",
             "| 队列 | 病例数 | 独立 bpv | 共享 bpv | 节省 |", "|---|---:|---:|---:|---:|"]
    identical = [r for r in rows if r["equal_masks"]=="True"]
    measurements = [("BraTS 四张原掩码相同",identical),*[(r["case"],[r]) for r in examples]]
    for name,group in measurements:
        v,original,new = (sum(int(r[k]) for r in group) for k in ("voxels","independent_bytes","measured_shared_bytes"))
        lines.append(f"| {name} | {len(group)} | {8*original/v:.6f} | {8*new/v:.6f} | {100*(1-new/original):.3f}% |")
    lines += ["", "48 个 BraTS 病例拆包后的四个序列逐一复现已验证的 A6 码流 SHA-256。另对 BraTS 和 IXI 各取冻结清单中首个同网格、掩码有差异的病例。支撑改变的序列按并集重新编码和解码并核对体素 SHA-256，支撑相同的序列复核原无损码流 SHA-256。", "",
              "## 全队列掩码字节核算", "",
              "| 队列 | 病例数 | 原掩码全部相同 | 独立 bpv | 仅掩码及封装节省 bpv |", "|---|---:|---:|---:|---:|"]
    for ds in SERIES:
        group = [r for r in rows if r["dataset"]==ds and r["equal_masks"] in ("True","False")]
        v = sum(int(r["voxels"]) for r in group)
        mask_saving = 8*sum(int(r["fixed_payload_saving"]) for r in group)/v
        base = 8*sum(int(r["independent_bytes"]) for r in group)/v
        lines.append(f"| {ds} | {len(group)} | {sum(r['equal_masks']=='True' for r in group)} | {base:.6f} | {mask_saving:.6f} |")
    lines += ["", "IXI 配对队列为 116 例，另有 1 例的两卷网格尺寸不同，按单序列保留。末列只核算独立掩码、并集掩码和容器头的物理字节差。并集内新增的零体素会改变序列编码载荷，完整队列的共享码率仍需逐卷实测。", "",
              "[逐病例掩码核算](mask-audit.csv)", ""]
    (OUT/"results.md").write_text("\n".join(lines),encoding="utf8")


def run(examples):
    OUT.mkdir(parents=True,exist_ok=True)
    cases = groups()
    if not examples:
        with ThreadPoolExecutor(3) as pool:
            rows = list(pool.map(measure,cases))
        assert len(rows)==242
        write_csv(OUT/"mask-audit.csv",rows)
        for ds in SERIES:
            paired = [r for r in rows if r["dataset"]==ds and r["equal_masks"] is not None]
            for tag,group in (("same",[r for r in paired if r["equal_masks"]]),("all",paired)):
                if not group:
                    continue
                v = sum(r["voxels"] for r in group)
                a = sum(r["independent_bytes"] for r in group)
                s = sum(r["fixed_payload_saving"] for r in group)
                print(ds,tag,len(group),8*a/v,8*s/v,8*(a-s)/v,100*s/a,flush=True)
        return
    with (OUT/"mask-audit.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    targets = [next(r["case"] for r in rows if r["dataset"]==ds and r["equal_masks"]=="False") for ds in SERIES]
    a6.initialize()
    checked = []
    for group in cases:
        if group[0]["case"] in targets:
            result = measure(group,recode=True)
            a6.write(OUT/group[0]["dataset"]/(group[0]["case"]+".json"),result)
            print(json.dumps(result),flush=True)
            checked.append(result)
    report(rows,checked)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples",action="store_true")
    run(parser.parse_args().examples)
