"""Recompute path comparisons from independently verified physical streams."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

WORK=Path(__file__).resolve().parent
OUT=WORK.parent/"outputs/mrnet-path-study"
DIR=WORK/"mrnet-path-study"
LABEL={"isotropic":"固定棋盘格","rows":"固定先补行","columns":"固定先补列",
       "implicit":"由锚点选路","search":"实际编码三路择短"}
NAMES=list(LABEL)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def measure(cases, fixed):
    voxels=sum(r["voxels"] for r in cases)
    sizes={name:sum(r["proofs"][name]["bytes"] for r in cases) for name in NAMES}
    stats={name:dict(bytes=value,bpv=value*8/voxels,extra_bytes=value-sizes[fixed],
                     change_pct=100*(value/sizes[fixed]-1)) for name,value in sizes.items()}
    winners=Counter()
    proxy=Counter()
    match=0
    enc_fixed=0
    enc_search=0
    proxy_seconds=0
    for r in cases:
        proof=r["proofs"]
        best=proof["search"]["route"]
        selected=proof["implicit"]["route"]
        winners[best]+=1
        proxy[selected]+=1
        match+=proof[selected]["bytes"]==min(proof[k]["bytes"] for k in NAMES[:3])
        assert proof["search"]["bytes"]==proof[best]["bytes"]+1
        assert proof["implicit"]["bytes"]==proof[selected]["bytes"]
        info=r["encoding"]
        base=r["anchor"]["anchor_encode_seconds"]+info["cdf_build_seconds"]
        enc_fixed+=base+info["results"][fixed]["refinement_seconds"]
        enc_search+=base+sum(info["results"][name]["refinement_seconds"] for name in NAMES[:3])
        proxy_seconds+=r["anchor"]["proxy_seconds"]
    return dict(count=len(cases),voxels=voxels,streams=stats,winning_routes=dict(winners),
                implicit_routes=dict(proxy),proxy_hits=match,proxy_seconds=proxy_seconds,
                measured_components_seconds_fixed=enc_fixed,measured_components_seconds_search=enc_search,
                search_to_fixed_time_ratio=enc_search/enc_fixed)


def main():
    protocol=read(OUT/"protocol.json")
    fixed=read(OUT/"fixed-selection.json")["fixed"]
    assert protocol["source_sha256"]==sha256((WORK/"mrnet_path_study.py").read_bytes()).hexdigest()
    sets={k:[read(OUT/(c+".json")) for c in protocol[k]] for k in ("dev","check")}
    rows=sets["dev"]+sets["check"]
    directional={r["case"]:read(OUT/(r["case"]+"-directional.json")) for r in rows}
    for row in rows:
        case=row["case"]
        for mode,result in row["proofs"].items():
            raw=(DIR/case/(mode+".stream")).read_bytes()
            assert result["exact"] and result["voxel_sha256"]==row["anchor"]["source"]
            assert result["bytes"]==len(raw) and result["stream_sha256"]==sha256(raw).hexdigest()
        assert directional[case]["exact"] and directional[case]["source_sha256"]==row["anchor"]["source"]
    groups={k:measure(rr,fixed) for k,rr in sets.items()}
    for k,rr in sets.items():
        d=[directional[r["case"]] for r in rr]
        groups[k]["directional"]={mode:8*sum(v[mode] for v in d)/groups[k]["voxels"] for mode in ("rows","columns")}
        groups[k]["directional"]["rows_win"]=sum(v["rows"]<v["columns"] for v in d)
        groups[k]["directional"]["columns_win"]=sum(v["columns"]<v["rows"] for v in d)
        groups[k]["directional"]["choose_shortest_bpv"]=8*sum(min(v["rows"],v["columns"]) for v in d)/groups[k]["voxels"]
    summary={"frozen_fixed_route":fixed,"groups":groups,"cases":{r["case"]:r["proofs"] for r in rows}}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    check=groups["check"]
    lines=["# MRNet Coronal 空间恢复路径配对实验","",
           "本轮检验最细的一个平面内尺度。输入为原始 8 位整卷，A6 编码偶行、偶列上的四分之一体素。三条路径复用逐字节相同的锚点和灰度先验，随后先恢复一个四分之一子格，再分别编码剩余两个子格。后两组只能使用锚点和第一组提供的空间信息，各自仍可利用组内因果邻居和先前切片的误差。棋盘格先恢复奇行奇列，先行路径先恢复奇行偶列，先列路径先恢复偶行奇列。","",
           "三组的体素数、拟合参数容量、三组侧信息、组内扫描顺序、rANS 和概率校准规则相同。具体数值按同一算法逐卷、逐组重新拟合并写入码流。通用预测器按可用邻域选取对称样本；先恢复的子格决定后两组能读取哪些位置。这里的棋盘格对应对角点同时细化的两阶段几何。其后两组分开封包，以便与单轴方案匹配开销。","",
           f"固定路径在 0017、0685 两卷上按合计物理字节选出，为{LABEL[fixed]}。在既定六卷训练域复核前锁定。锚点预测规则和三路择短的路径信令同时预设。六卷参与过既有神经权重拟合。正式测试、Z 轴细化和跨模态数据另待验证。","",
           "| 统一预测器 | 两卷开发 bpv | 六卷复核 bpv | 六卷相对冻结固定路径的字节差 |","|---|---:|---:|---:|"]
    for key in NAMES:
        lines.append(f"| {LABEL[key]} | {groups['dev']['streams'][key]['bpv']:.6f} | {check['streams'][key]['bpv']:.6f} | {check['streams'][key]['extra_bytes']:+,} |")
    lines+=["","完整文件计入体素、空间支撑、系数、尺度、概率表、包头与路径标识。三种固定方案与隐式选择都占用同样的实验模式字段。显式搜索另用一个字节传输每卷路径，解码只走选中的一路。bpv 按总体素数加权。各组共用同一份既有权重和原生库，按既有口径共 590,083 字节，表中不摊入每卷。该实验还依赖复现包内的 Python 实现。","",
           f"隐式选路将已解码的锚点再降一级，依次模拟三条路径，按整数插值误差代理分数选路。六卷命中实际最短路径 {check['proxy_hits']}/6。实际三路搜索与固定路径的编码计时分量合计分别为 {check['measured_components_seconds_search']:.1f} 秒和 {check['measured_components_seconds_fixed']:.1f} 秒，比值为 {check['search_to_fixed_time_ratio']:.2f}。两者都只计一次锚点编码和基础概率表构建，另加对应路径的细化编码时间。隐式规则六卷耗时合计 {check['proxy_seconds']:.3f} 秒。并发环境下测得这些分量，未计进程启动及数据集读取。","",
           "| 病例 | 棋盘格字节 | 先行字节 | 先列字节 | 锚点选路 | 实际最短 | 选路额外字节¹ |","|---|---:|---:|---:|---|---|---:|"]
    for r in rows:
        p=r["proofs"]
        gap=p["implicit"]["bytes"]-min(p[k]["bytes"] for k in NAMES[:3])
        lines.append(f"| {r['case']} | {p['isotropic']['bytes']:,} | {p['rows']['bytes']:,} | {p['columns']['bytes']:,} | {LABEL[p['implicit']['route']]} | {LABEL[p['search']['route']]} | {gap:,} |")
    lines+=["","¹ 隐式选路相对该卷最短固定候选的数据量差，未含显式搜索的一个字节。","",
            "## 方向专用预测器复核","",
            "另用上一轮的两步单轴细化编解码器对照两种顺序，此时三个四分之一子格的组包规则与主实验不同。先行与先列双方都启用逐卷概率校准，逐卷锚点和灰度先验已核实完全相同。该项可判定专用实现内部的方向偏好。跨两种实现比较同时改变了分组与预测器，无法单独归因。","",
            "| 病例组 | 专用先行 bpv | 专用先列 bpv | 先行胜出 |","|---|---:|---:|---:|"]
    for k,name in (("dev","开发"),("check","复核")):
        d=groups[k]["directional"]
        lines.append(f"| {name} | {d['rows']:.6f} | {d['columns']:.6f} | {d['rows_win']}/{groups[k]['count']} |")
    directions=check["directional"]
    choices="、".join(f"{LABEL[mode]} {n} 卷" for mode,n in check["winning_routes"].items())
    upper=check["streams"][fixed]["bytes"]-check["streams"]["search"]["bytes"]+len(sets["check"])
    lines+=["","## 假设检验","",
            f"六卷中，通用预测器实际最短的路径为{choices}。在本轮三条候选和整卷一次决策的条件下，假设路径信令完全免费，逐卷最优相对开发集冻结路径最多可节省 {upper:,} 字节。这个量刻画了给选路器留下的收益空间。若候选路径之间没有逐例交叉，更准确的选路器也无法增加该上限。","",
            f"方向专用预测器先行胜出 {directions['rows_win']}/6 卷，先列胜出 {directions['columns_win']}/6 卷。该组的两条候选若逐卷择短，合计为 {directions['choose_shortest_bpv']:.6f} bpv，现有码流的方向字段已经分配一个字节。","",
            "实验使用数组行列上的灰度统计，未引入扫描几何或物理体素间距。有关层厚、Z 轴优先级和跨尺度路径的假设仍需单独设计对照。"]
    lines+=["","所有主实验的 40 个整卷码流都在独立于编码的进程中解码，与源 NPY 的尺寸、uint8 类型及逐体素值核对。方向专用组复用 8 份先行证明，新生成的 8 个先列码流全部单独解码。逐卷指纹、字节数和耗时见同目录 JSON。","",
            "## 相关方法边界","",
            "Coifman 和 Wickerhauser 研究过按信息代价选择表示基。Chang、Maleki 和 Girod 结合方向自适应滤波与梅花形采样。若推进到新方法，需要具体说明医学体素如何驱动每一级空间依赖的选择、解码端如何获得该选择，以及相对最强固定分解能省多少完整字节。[最佳基选择](https://doi.org/10.1109/18.119732) · [方向自适应梅花形提升](https://doi.org/10.1109/MMSP.2005.248564)","",
            "复现实验需要既有 A6 环境、MRNet M0 权重、MRNet 归档及上轮方向专用先行码流。增量包解压至同一实验的 work 目录。主实验入口为 `python run_mrnet_path_study.py`，独立文件解码入口为 `python mrnet_path_study.py decode-file volume.stream restored.npy`。方向专用补充对照分别运行 `python mrnet_path_directional.py encode` 和 `python mrnet_path_directional.py verify`。",""]
    (OUT/"results.md").write_text("\n".join(lines),encoding="utf8")
    with ZipFile(OUT/"path-study-update.zip","w",ZIP_DEFLATED) as archive:
        for name in ["mrnet_path_study.py","run_mrnet_path_study.py","mrnet_path_directional.py",
                     "mrnet_lattice.py","mrnet_cdf_fit.py","mrnet_uint8.py","report_mrnet_path.py"]:
            archive.write(WORK/name,name)
    print(json.dumps(groups,indent=2))


if __name__=="__main__": main()
