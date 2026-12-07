"""Run and resume the frozen A6 evaluation with one common support per same-grid case."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
import argparse
import csv
import json
from itertools import zip_longest

from a6_shared_support import OUT, a6, groups, measure, pilot, stream_path, unpack, write_csv


def record_paths(ds, case):
    return OUT/ds/(case+".a6union"), OUT/"verified"/ds/(case+".json")


def check_standalones(group):
    size = 0
    for j in group:
        proof = a6.read(pilot.proof_path(j))
        path = stream_path(j)
        assert proof["exact"] and proof["decode"]["sha256"]==j["sha256"]
        assert a6.digest(path)==proof["stream_sha256"] and path.stat().st_size==proof["bytes"]
        size += path.stat().st_size
    return size


def check_existing(bundle, group):
    parts = list(unpack(bundle.read_bytes()))
    assert len(parts)==len(group)
    for data,j in zip(parts,group):
        ds,case,modality = pilot.volume_id(j)
        proof = a6.read(pilot.proof_path(j))
        if a6.impl.sha_bytes(data)==proof["stream_sha256"]:
            assert proof["exact"] and proof["decode"]["sha256"]==j["sha256"]
        else:
            restored = a6.decode_volume(data,expected=(ds,modality))
            assert restored.shape==tuple(proof["shape"]) and restored.dtype.str==proof["dtype"]
            assert a6.impl.sha_bytes(restored)==j["sha256"]


def run_case(group, mask_row):
    ds,case,_ = pilot.volume_id(group[0])
    bundle, path = record_paths(ds,case)
    sources = [j["sha256"] for j in group]
    common_grid = mask_row["equal_masks"]!=""
    if path.exists():
        r = a6.read(path)
        if (sources==r["source_sha256"] and r["common_grid"]==common_grid
                and ((common_grid and bundle.is_file() and a6.digest(bundle)==r["bundle_sha256"]
                      and bundle.stat().st_size==r["bytes"])
                     or (not common_grid and check_standalones(group)==r["bytes"]))):
            return r
    if not common_grid:
        actual = check_standalones(group)
    elif bundle.exists():
        check_existing(bundle,group)
        actual = bundle.stat().st_size
    else:
        result = measure(group,recode=True)
        actual = result["measured_shared_bytes"]
        assert actual==bundle.stat().st_size
    n = sum(j["voxels"] for j in group)
    assert n==int(mask_row["voxels"])
    r = dict(dataset=ds,case=case,volumes=len(group),voxels=n,common_grid=common_grid,
             independent_bytes=int(mask_row["independent_bytes"]),bytes=actual,
             bundle_sha256=a6.digest(bundle) if common_grid else None,source_sha256=sources)
    a6.write(path,r)
    return r


def summary(rowset):
    v = sum(r["voxels"] for r in rowset)
    joint = sum(r["bytes"] for r in rowset)
    sep = sum(r["independent_bytes"] for r in rowset)
    return dict(cases=len(rowset),volumes=sum(r["volumes"] for r in rowset),voxels=v,
                joint_bytes=joint,independent_bytes=sep,joint_bpv=8*joint/v,
                independent_bpv=8*sep/v,savings_pct=100*(1-joint/sep))


def publish(rows):
    brats = [r for r in rows if r["dataset"]=="brats"]
    ixi = [r for r in rows if r["dataset"]=="ixi"]
    paired = [r for r in ixi if r["common_grid"]]
    assert (len(brats),len(ixi),len(paired))==(125,117,116) and all(r["common_grid"] for r in brats)
    totals = {name:summary(cohort) for name,cohort in (
        ("brats",brats),("ixi_paired",paired),("ixi_all",ixi))}
    assert [r["volumes"] for r in totals.values()]==[500,232,234]
    a6.write(OUT/"full-summary.json",totals)
    write_csv(OUT/"full-cases.csv",sorted(rows,key=lambda r:(r["dataset"],r["case"])))
    title = "# A6 病例共享掩码全量结果"
    lines = [title,"","| 队列 | 病例 | 序列卷 | 联合 bpv | 独立 bpv | 节省 |",
             "|---|---:|---:|---:|---:|---:|"]
    for key,label in (("brats","BraTS 四序列"),("ixi_paired","IXI 配对 T2/PD"),("ixi_all","IXI 含补充单序列")):
        s = totals[key]
        lines.append(f"| {label} | {s['cases']} | {s['volumes']} | {s['joint_bpv']:.6f} | {s['independent_bpv']:.6f} | {s['savings_pct']:.3f}% |")
    lines += ["","每个同网格病例的多个序列共用一份非零支撑并集，采用发布版 A6 单序列强度预测和原权重。"
              "码率按完整文件的比特数除以各序列总体素数计算，含掩码、序列载荷、封装和浮点恢复数据。"
              "共享软件、权重与 NIfTI 元数据另计。IXI 有 1 例的两卷网格尺寸不同，全部队列计入该例两个独立文件的实际字节。",
              "","在并集上重编码的序列逐卷解码并核对原始体素 SHA-256，复用的载荷逐字节核对已通过整卷解码的原序列码流。"
              "全部病例文件字节数及指纹见[逐病例明细](full-cases.csv)。",""]
    (OUT/"full-results.md").write_text("\n".join(lines),encoding="utf8")
    print(json.dumps(totals),flush=True)


def run(workers, assist=False):
    with (OUT/"mask-audit.csv").open(newline="") as f:
        audit = {(r["dataset"],r["case"]):r for r in csv.DictReader(f)}
    batches = groups()
    known,remaining = [],{ds:[] for ds in ("brats","ixi")}
    for group in batches:
        ds,case,_ = pilot.volume_id(group[0])
        bundle,record = record_paths(ds,case)
        if record.exists() or bundle.exists() or audit[ds,case]["equal_masks"]=="":
            known.append(group)
        else:
            remaining[ds].append(group)
    ordered = known+[g for pair in zip_longest(remaining["brats"],remaining["ixi"]) for g in pair if g]
    if assist:
        # The primary takes cases in forward order. Work backward and leave
        # enough forward cases for its running and queued tasks.
        entries = [(g, g[0]["dataset"], g[0]["case"]) for g in ordered]
        with ProcessPoolExecutor(workers,initializer=a6.initialize) as pool:
            active = {}
            while True:
                missing = [(g,ds,case) for g,ds,case in entries
                           if (ds,case) not in active and not record_paths(ds,case)[1].exists()]
                for g,ds,case in reversed(missing[12:]):
                    if len(active)>=workers:
                        break
                    active[ds,case] = pool.submit(run_case,g,audit[ds,case])
                if not active:
                    return
                completed,_ = wait(active.values(),return_when=FIRST_COMPLETED)
                for key,future in list(active.items()):
                    if future in completed:
                        r = future.result()
                        del active[key]
                        print(r["dataset"],r["case"],r["bytes"],flush=True)
    with ProcessPoolExecutor(workers,initializer=a6.initialize) as pool:
        active = [pool.submit(run_case,g,audit[g[0]["dataset"],g[0]["case"]]) for g in ordered]
        rows = []
        try:
            for future in as_completed(active):
                r = future.result()
                rows.append(r)
                print(len(rows),r["dataset"],r["case"],r["bytes"],flush=True)
        except BaseException:
            for future in active:
                future.cancel()
            raise
    publish(rows)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--assist",action="store_true")
    opts = p.parse_args()
    run(opts.workers,opts.assist)
