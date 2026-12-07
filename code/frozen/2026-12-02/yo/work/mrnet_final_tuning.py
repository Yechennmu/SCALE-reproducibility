"""One predeclared encoder-only grid for the frozen MRNet Coronal raster model."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import mrnet_anchor_study as frozen
from mrnet_cdf_fit import Fit, NBIN, NCTX
from mrnet_path_study import DEV, CHECK, source
from mrnet_uint8 import gaussian_filter1d
from run_mrnet_coronal_formal import initialize

np = frozen.np
a6 = frozen.a6
WORK = Path(__file__).resolve().parent
OUT = WORK.parent/"outputs/mrnet-final-tuning"
STATE = WORK/"mrnet-final-tuning"
BASE = (3.0,36)
GRID = (BASE, *(p for p in product((1.5,3.0,6.0),(8,36,128)) if p!=BASE))


def tag(params):
    sigma, count = params
    return f"s{sigma:g}-p{count}"


def prior_with_sigma(src,sigma):
    hist = np.stack([np.bincount(plane.ravel(),minlength=256)[1:] for plane in src])
    smooth = gaussian_filter1d(hist.astype(float),sigma,axis=1,mode="nearest")
    ratio = (hist+.5)/(smooth+.5)
    return np.rint(np.sqrt(ratio)*42).clip(0,255).astype("u1").tobytes()


def finish_with_pseudocount(fit,pseudocount):
    gain = np.ones_like(fit.observed)
    for _ in range(4):
        expected = np.zeros_like(gain)
        for group,n,probs in fit.rows:
            normalized = probs*gain[group]
            normalized *= (n/normalized.sum(axis=1))[:,None]
            for b in range(NBIN):
                expected[:,b] += np.bincount(group,weights=normalized[:,b],minlength=NCTX)
        gain *= ((fit.observed+pseudocount)/(expected+pseudocount))**.83
        gain = np.clip(gain,.09,11.)
    return np.rint(16*np.log2(gain)).clip(-56,56).astype("i1").tobytes()


def tuned_encode(src,params):
    sigma,count = params
    with patch.object(frozen,"prior_bytes",lambda volume: prior_with_sigma(volume,sigma)), \
         patch.object(Fit,"finish",lambda self: finish_with_pseudocount(self,count)):
        return frozen.encode(src,"raster")


def packets(payload):
    reader = frozen.codec.Reader(payload)
    result = []
    while reader.at<len(reader.b):
        result.append(bytes(reader.packet()))
    return result


def run_case(case,params,action):
    src = source(case)
    proof = a6.read(frozen.OUT/f"{case}-raster.json")
    ref_path = frozen.STATE/f"{case}-raster.stream"
    if not proof["exact"] or a6.digest(ref_path)!=proof["stream_sha256"] or frozen.hash_array(src)!=proof["source_sha256"]:
        raise ValueError("Input or frozen model result mismatch")
    ref = ref_path.read_bytes()
    path = STATE/f"{case}-{tag(params)}.stream"
    if action=="encode":
        data = tuned_encode(src,params)
        if params==BASE and data!=ref:
            raise ValueError(f"Baseline failed byte-exact reproduction for {case}")
        a6.atomic_data(path,data)
        return
    data = path.read_bytes()
    result = frozen.decode(data)
    if result.dtype!=src.dtype or not np.array_equal(result,src):
        raise ValueError("Independent frozen decoder mismatch")
    head,parts = frozen.unpack(data)
    base_head,original = frozen.unpack(ref)
    if head!=base_head or (params[0]==BASE[0] and parts[0]!=original[0]):
        raise ValueError("Header or unchanged prior mismatch")
    for stage in range(1,4):
        base_packets = packets(original[stage])
        new_packets = packets(parts[stage])
        fixed = (0,1,2) if stage==1 else (0,1,2,4)
        if len(base_packets)!=len(new_packets) or any(base_packets[i]!=new_packets[i] for i in fixed):
            raise ValueError(f"Prediction, mask or scale changed in stage {stage}")
    if params==BASE and data!=ref:
        raise ValueError("Frozen control mismatch")
    return dict(case=case,params=params,voxels=src.size,baseline_bytes=len(ref),bytes=len(data),exact=True,
                voxel_sha256=proof["source_sha256"],sha256=a6.digest(path),reference_sha256=proof["stream_sha256"])


def evaluate(cases,configs):
    jobs = list(product(cases,configs))
    rows = []
    for phase in ("encode","verify"):
        with ProcessPoolExecutor(3,initializer=initialize) as pool:
            futures = {pool.submit(run_case,c,p,phase):(c,p) for c,p in jobs}
            for f in as_completed(futures):
                result = f.result()
                c,p = futures[f]
                if result:
                    rows.append(result)
                    print(phase,c,tag(p),result["bytes"],flush=True)
                else:
                    print(phase,c,tag(p),flush=True)
    return rows


def main():
    before = a6.read(frozen.OUT/"selection.json")["source_hashes"]
    for name,digest in before.items():
        base = frozen.STATE if name.endswith(".dll") else WORK
        if a6.digest(base/name)!=digest:
            raise ValueError("Frozen encoder or library changed")
    a6.write(OUT/"protocol.json",dict(baseline=BASE,grid=GRID,development=DEV,check=CHECK,
             metric="total physical stream bytes of both development volumes",promotion_pct=1,
             decoder="original mrnet_anchor_study.decode",frozen_hashes=before),immutable=True)
    rows = evaluate(DEV,GRID)
    totals = {p:sum(r["bytes"] for r in rows if r["params"]==p) for p in GRID}
    best = min(GRID,key=totals.get)
    base_bytes = totals[BASE]
    gain = 100*(1-totals[best]/base_bytes)
    a6.write(OUT/"selection.json",dict(best=best,baseline=BASE,best_bytes=totals[best],
             baseline_bytes=base_bytes,development_improvement_pct=gain),immutable=True)
    checked = evaluate(CHECK,[best]) if gain>=1 else []
    a6.write(OUT/"summary.json",dict(development=rows,check=checked,chosen=best,gain_pct=gain))
    n = sum(r["voxels"] for r in rows if r["params"]==BASE)
    lines = ["# MRNet Coronal 栅格锚点版最终调参", "",
             "在 0017、0685 两卷开发数据上预设九组编码参数。σ 是生成灰度先验时沿灰度轴平滑的高斯标准差，"
             "伪计数控制概率校准对观测频数的平滑强度。每组按两份物理文件的总字节数排序。", "",
             "| σ（灰度级） | 校准伪计数 | 0017 字节 | 0685 字节 | 合计 bpv | 相对基线节省 |",
             "|---:|---:|---:|---:|---:|---:|"]
    for p in sorted(GRID):
        by_case = {r["case"]:r["bytes"] for r in rows if r["params"]==p}
        lines.append(f"| {p[0]:g} | {p[1]} | {by_case['0017']:,} | {by_case['0685']:,} | "
                     f"{8*totals[p]/n:.6f} | {100*(1-totals[p]/base_bytes):+.3f}% |")
    lines.extend(["",f"开发集最小码流对应 σ={best[0]:g}、伪计数={best[1]}。相对原参数 "
                  f"σ=3、伪计数=36，两卷合计节省 {base_bytes-totals[best]:,} 字节，降幅 {gain:.3f}%。",
                  "两卷原参数均逐字节复现既有参考码流，18 个完整码流均由原版解码器在独立进程中逐体素验收。"
                  "三个阶段的预测系数、掩码与尺度数据经逐包比对相同。灰度先验、编码概率及相应载荷按实际文件计费。"])
    if not checked:
        lines.append("本轮止于两卷开发集，正式成绩沿用已完成的 120 卷基线评测。")
    else:
        cb = sum(r["baseline_bytes"] for r in checked)
        ct = sum(r["bytes"] for r in checked)
        cn = sum(r["voxels"] for r in checked)
        lines.append(f"六卷训练域复核从 {8*cb/cn:.6f} 降至 {8*ct/cn:.6f} bpv，合计变化 {100*(ct/cb-1):+.3f}%。")
    (OUT/"results.md").write_text("\n".join([*lines,""]),encoding="utf8")
    print("winner",best,gain,flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        main()
    else:
        op,sigma,count,src,dest = sys.argv[1:]
        if op!="encode-file":
            raise ValueError(op)
        a6.impl.vc.pilot.initialize()
        src_array = np.load(src,allow_pickle=False)
        with Path(dest).open("xb") as f:
            f.write(tuned_encode(src_array,(float(sigma),int(count))))
