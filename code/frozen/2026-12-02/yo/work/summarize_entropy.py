"""Summarize matched physical bytes and arithmetic events across the frozen cohort."""
import csv
from pathlib import Path

from replay_entropy import OUT, REPLAY, a6, jobs, np


def summarize():
    groups = {}
    for kind in ("development", "trabit"):
        for job in jobs(kind):
            p=REPLAY/f'{kind}-{job["dataset"]}-{job["case"]}.json'
            row=a6.read(p)
            if job["dataset"]=="ct":
                inter=a6.read(REPLAY/f'inter-ct-{job["case"]}.json')
                row["variants"]["P4"]=inter["variants"]["P4"]
                row["inter_slice_previous_abs_ge_8_by_scale"]=inter["inter_slice_previous_abs_ge_8_by_scale"]
            if job["dataset"]=="mrnet":
                combined=a6.read(REPLAY/f'combined-mrnet-{job["case"]}.json')
                row["variants"]["P5-Magnitude-History"]=combined["variants"]["P5-Magnitude-History"]
            groups.setdefault(job["dataset"],[]).append(row)
    rows=[]
    for domain, cases in groups.items():
        for case in cases:
            for k, entry in case["variants"].items():
                rows.append({"dataset":domain,"case":case["case"],"mode":k,"voxels":case["voxels"],
                             "range_bytes":entry["range_bytes"],"physical_bytes":entry["physical_bytes"],
                             "physical_bpv":entry["physical_bpv"],"sha256":entry["sha256"]})
    with (OUT/"replay-volumes.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary={}
    for domain, cases in groups.items():
        voxels=sum(c["voxels"] for c in cases)
        variants={}
        for mode in cases[0]["variants"]:
            r=[c["variants"][mode] for c in cases]
            size=sum(t["physical_bytes"] for t in r)
            base=sum(c["variants"]["E0"]["physical_bytes"] for c in cases)
            variants[mode]={"bpv":8*size/voxels,"bytes":size,"delta_bpv":8*(size-base)/voxels,
                            "delta_bytes":size-base,"range_bytes":sum(t["range_bytes"] for t in r)}
        code=sum(c["counters"]["range_actual_bytes"] for c in cases)
        symbols=sum(v["count"] for c in cases for v in c["counters"]["scale"])
        audit={}
        for mode in cases[0]["counters"]["events"]:
            event_total=sum(c["counters"]["events"][mode]["events"] for c in cases)
            bits=sum(c["counters"]["events"][mode]["ideal_bits"] for c in cases)
            audit[mode]={"events":event_total,"ideal_bits":bits,"ideal_bpv":bits/voxels}
        scales=[]
        for k in range(11):
            r=[v for c in cases for v in c["counters"]["scale"] if v["k"]==k]
            n=sum(v["count"] for v in r)
            active=sum(v["count"]-v["integer_residual_zero_count"] for v in r)
            scales.append({"k":k,"occupancy_pct":100*n/symbols,"count":n,
                           "proxy":float(64*np.exp((k-5)/2.4)),
                           "mean_abs_nonzero":sum(v["nonzero_absolute_residual_mean"]*(v["count"]-v["integer_residual_zero_count"])
                                                 for v in r)/active if active else None,
                           "ideal_bps":sum(v["ideal_bits_per_residual"]*v["count"] for v in r)/n if n else None})
        totals={key:sum(c["side_information"][key] for c in cases) for key in cases[0]["side_information"]}
        totals["range_packet_bytes"]=code
        totals["signed_integer_zero_pct"]=100*sum(v["integer_residual_zero_count"] for c in cases
                                                for v in c["counters"]["scale"])/symbols
        totals["actual_coded_symbol_zero_pct"]=100*sum(v["mapped_zero_count"] for c in cases
                                                for v in c["counters"]["scale"])/symbols
        totals["rank_tail_ideal_bpv"]=sum(c["counters"]["rank_tail_magnitude_bits"] for c in cases)/voxels
        totals["range_padding_bits"]=sum(c["counters"]["range_padding_bits"] for c in cases)
        emissions=[REPLAY/f'emission-{domain}-{c["case"]}.json' for c in cases]
        if all(path.exists() for path in emissions):
            counted=[a6.read(path) for path in emissions]
            emitted=np.sum([row["emitted_bytes_per_index"] for row in counted],axis=0)
            finalized=sum(row["finalization_bytes"] for row in counted)
            if int(emitted.sum())+finalized!=code:
                raise ValueError("Physical range bytes differ from the sum of trace counters")
            for row, size in zip(scales, emitted):
                row["bytes_emitted_while_coding_index"]=int(size)
            totals["range_finalization_bytes"]=finalized
        occupancy=[c["counters"]["context_occupancy"] for c in cases]
        summary[domain]={"cases":[c["case"] for c in cases],"voxels":voxels,"raw_symbol_count":symbols,
                         "variants":variants,"audit":audit,"scales":scales,"overhead":totals,"occupancy":occupancy}
        if domain=="ct":
            matrix=np.asarray([c["inter_slice_previous_abs_ge_8_by_scale"] for c in cases]).sum(axis=0)
            summary[domain]["previous_large_vs_current_by_scale"]=matrix.tolist()
    if (OUT/"frozen-candidates.json").exists():
        selected=a6.read(OUT/"frozen-candidates.json")
        for name, trial in selected.items():
            proofs=[]
            for case in summary[name]["cases"]:
                p=OUT/f"verify-{name}-{case}.json"
                if p.exists() and p.stat().st_size:
                    proofs.append(a6.read(p))
            summary[name]["selected"]=trial
            summary[name]["independent_full_roundtrips"]=proofs
    a6.write(OUT/"summary.json",summary)
    render(summary)


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def render(summary):
    names={"mrnet":"MRNet Coronal", "ct":"MosMedData C2", "trabit":"TRABIT 冻结参考"}
    text=["# A6 固定残差的码率审计","",
          "MRNet 和 CT 各回放两例此前从神经拟合中留出的开发卷。尺度查找表另用每域一例训练卷拟合。"
          "TRABIT 采用 3 例冻结先导码流作为参考。正式测试队列未参与筛选。所有 E0 物理码流逐字节复现。","",
          "## 算术事件及物理成本","",
          "| 数据域 | 整数零残差比 | 实际零符号比 | 零事件理想 bpv | 符号理想 bpv | 幅度理想 bpv | 长尾幅度理想 bpv | 实际 range bpv | 完整 bpv |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for domain,row in summary.items():
        o=row["overhead"]
        z,s,e,m=[row["audit"][key]["ideal_bpv"] for key in ("mapped_zero","mapped_sign","rank_exponent","rank_mantissa")]
        text.append(f"| {names[domain]} | {o['signed_integer_zero_pct']:.2f}% | {o['actual_coded_symbol_zero_pct']:.2f}% | "
                    f"{z:.5f} | {s:.5f} | {e+m:.5f} | {o['rank_tail_ideal_bpv']:.5f} | "
                    f"{8*o['range_packet_bytes']/row['voxels']:.5f} | {row['variants']['E0']['bpv']:.5f} |")
    text+=["","这里的整数残差采用编码器的有符号 16 位环绕表示。E0 的零事件和符号事件作用于叠加静态预测并环绕后的符号。"
           "幅度是指数和尾数事件之和，长尾定义为幅度秩指数≥8，属于幅度成本的一部分。E0 没有独立逃逸符号。"
           "range packet 字节包括每帧收尾，Brotli 联合封装后只有完整物理码流有可加的总字节数。","",
           "| 数据域 | 粗层原始 bpv | 掩码物理 bpv | 系数包原始字节 | 神经舍入包原始字节 |",
           "|---|---:|---:|---:|---:|"]
    for domain,row in summary.items():
        o=row["overhead"]
        text.append(f"| {names[domain]} | {8*o['coarse_bytes']/row['voxels']:.5f} | {8*o['mask_bytes']/row['voxels']:.5f} | "
                    f"{o['coefficient_raw_bytes']:,} | {o['rounding_bytes']:,} |")
    text+=["","## 固定残差回放","",
           "增量含每卷的模式标识与参数。E1 使用从独立训练卷拟合的单调 Rice 参数表。E2 使用由尺度和局部细节分组的在线离散直方图，长尾用 16 位逃逸。"
           "E2 若部署还需分摊额外解码实现开销。P2-Magnitude 将概率上下文的对数幅值步长从 8 降到 2。"
           "P4 用相同多尺度阶段的上一切片同位置已恢复残差幅度，为当前帧重分配一个局部细节位。","",
           "| 模式 | MRNet Δbpv | CT Δbpv |","|---|---:|---:|"]
    modes=list(dict.fromkeys(name for domain in ("mrnet","ct") for name in summary[domain]["variants"]))
    for mode in modes:
        text.append("| "+mode+" | "+" | ".join(fmt(summary[d]["variants"].get(mode,{}).get("delta_bpv"),5) for d in ("mrnet","ct"))+" |")
    adjacent=np.asarray(summary["ct"]["previous_large_vs_current_by_scale"]).sum(axis=0)
    previous_low,previous_high=100*adjacent[:,1]/adjacent.sum(axis=1)
    text+=["", f"CT 在同尺度、同相位的相邻切片上，前一残差绝对值小于 8 时，当前绝对值达到 8 的比例为 {previous_low:.2f}%。"
           f"前一残差达到 8 时为 {previous_high:.2f}%。P4 对这项依赖的当前编码实现使码流增大。"]
    text+=["原 A6 在预测端读取相邻切片的部分重建强度，在算术编码端保留卷内累计计数。"
           "局部残差活动在每帧开始时重置，原实现没有从上一切片的同位置读取最终残差。"]
    text+=["","## 神经尺度索引","",
           "源代码将神经尺度量化为 0–10。该索引影响自适应状态的尺度分组及历史活动更新。"
           "训练代理尺度仅用于诊断。实际成本使用 range coder 选择的 12 位概率计算。",""]
    for domain,row in summary.items():
        text+=[f"### {names[domain]}","","| k | 样本占比 | 训练代理尺度 | 非零残差平均绝对值 | 算术理想 bit/符号 | range 发出的字节 |",
               "|---:|---:|---:|---:|---:|---:|"]
        for scale in row["scales"]:
            text.append(f"| {scale['k']} | {scale['occupancy_pct']:.2f}% | {scale['proxy']:.2f} | "
                        f"{fmt(scale['mean_abs_nonzero'],3)} | {scale.get('bytes_emitted_while_coding_index','—')} |")
        if "range_finalization_bytes" in row["overhead"]:
            count=row["overhead"]["range_finalization_bytes"]
            text+=["",f"按当前符号索引记录 range 状态实际发出的字节。进位延迟会影响归属，帧收尾另计 {count:,} 字节。"]
        if "selected" in row:
            text+=["",f"冻结配置为 {row['selected']['mode']}，本组已完成 {len(row['independent_full_roundtrips'])} 例独立整卷解码。"]
        text.append("")
    a6.atomic_data(OUT/"results.md","\n".join(text).encode("utf-8"))


if __name__=="__main__":
    summarize()

