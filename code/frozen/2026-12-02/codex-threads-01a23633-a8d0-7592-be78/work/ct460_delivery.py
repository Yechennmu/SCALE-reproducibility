"""Package the fixed CT encoder and audit the complete same-volume comparison."""
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

WORK=Path(__file__).resolve().parent
ROOT=WORK.parent
SOURCE=WORK/"ct460-net"
RUN=WORK/"ct460-net-3200"
OUT=ROOT/"outputs/mosmeddata-ct-460"
PACKAGE=OUT/"ct-causal-codec.zip"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def package():
    OUT.mkdir(parents=True,exist_ok=True)
    resources=read(RUN/"freeze.json")
    for entry in resources:
        if sha256(Path(entry["Path"]).read_bytes()).hexdigest()!=entry["Hash"].lower():
            raise ValueError("The implementation changed after configuration freeze")
    with ZipFile(PACKAGE,"w",compression=ZIP_DEFLATED) as archive:
        for name in ("ct_refine.dll","ct_refine.c","mosmed_anchor.c","local_net.h",
                     "train_residual.py","build_ct_refine.cmd","ct_grid_cli.py"):
            archive.write(SOURCE/name,name)
        # Pin the two encoder settings used by the benchmark for the normal entry point.
        code=(SOURCE/"ct_lattice.py").read_text()
        code=code.replace('int(os.environ.get("CT_NET_STEPS","550"))','3200')
        code=code.replace('int(os.environ.get("CT_GRID_LAYOUT","3"))','3')
        code=code.replace("magic not in (MAGIC,SCALE_MAGIC)","magic!=SCALE_MAGIC")
        archive.writestr("ct_lattice.py",code)
        archive.writestr("README.txt",
            "Windows x64 with AVX2. The benchmark used Python 3.10 and PyTorch 2.7.1+cu128.\n"
            "Install numpy and zstandard for decoding. Encoding also uses torch.\n"
            "python ct_grid_cli.py encode source.npy compressed.ctgrid\n"
            "python ct_grid_cli.py decode compressed.ctgrid restored.npy\n"
            "Arrays have Z,Y,X order and signed little-endian 16-bit storage.\n"
            "With nibabel, read np.ascontiguousarray(image.dataobj.get_unscaled().transpose(2,1,0)).\n"
            "Each volume carries two fitted networks, quantized coefficients, probability tables and support.\n"
            "The decoder runs integer inference on CPU. Output is the voxel stack.\n")
    print(PACKAGE)


def validated(folder,expected=None):
    rows={}
    for path in sorted(folder.glob("*/proof.json")):
        r=read(path)
        data=path.with_name("volume.stream").read_bytes()
        if not (r["exact"] and len(data)==r["bytes"]==sum(r["parts"])
                and sha256(data).hexdigest()==r["stream_sha256"]
                and path.parent.name==r["case"] and r["case"] not in rows):
            raise ValueError(f"Inconsistent proof for {path}")
        rows[r["case"]]=r
    if expected is not None and set(rows)!=set(expected):
        raise ValueError(f"Incomplete cohort under {folder}")
    return rows


def report():
    jpeg={r["case"]:r for r in read(WORK/"ct-lattice-scale/jpegxl-proof.json")}
    with (ROOT/"outputs/mosmeddata-ct-grid/volumes.csv").open(encoding="utf-8-sig") as f:
        previous={r["case"]:r for r in csv.DictReader(f)}
    linear=validated(WORK/"ct460-gap-3/test",jpeg)
    new=validated(RUN/"test",jpeg)
    if len(jpeg)!=45 or set(jpeg)!=set(previous):
        raise ValueError("Expected the original 45 CT-3 cases")
    rows=[]
    for case,r in new.items():
        ref=previous[case]
        if (r["source_sha256"]!=linear[case]["source_sha256"] or r["source_sha256"]!=ref["source_sha256"]
                or not jpeg[case]["exact"] or jpeg[case]["bytes"]!=r["jpegxl_bytes"]
                or r["jpegxl_bytes"]!=int(ref["jpegxl_bytes"]) or r["voxels"]!=int(ref["voxels"])):
            raise ValueError(f"Input or comparison differed for {case}")
        bpv=8*r["bytes"]/r["voxels"]
        rows.append(dict(case=case, voxels=r["voxels"], new_bytes=r["bytes"],new_bpv=bpv,
                         at_or_below_4_60=bpv<=4.6, old_grid_bytes=int(ref["ct_grid_bytes"]),
                         two_level_linear_bytes=linear[case]["bytes"], jpegxl_bytes=r["jpegxl_bytes"],
                         jpegxl_bpv=8*r["jpegxl_bytes"]/r["voxels"], exact=True,
                         source_sha256=r["source_sha256"],new_stream_sha256=r["stream_sha256"],
                         jpegxl_stream_sha256=jpeg[case]["sha256"]))
    with (OUT/"volumes.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    sums={k:sum(r[k] for r in rows) for k in ("voxels","new_bytes","old_grid_bytes","two_level_linear_bytes","jpegxl_bytes")}
    vox,size,old,lin,xl=(sums[k] for k in ("voxels","new_bytes","old_grid_bytes","two_level_linear_bytes","jpegxl_bytes"))
    target=int(Decimal("4.60")*vox/8)
    package_size=PACKAGE.stat().st_size
    summary={**sums,"verified":len(rows),"target_bpv":4.6,"target_max_bytes":target,"target_met":size<=target,
             "new_bpv":8*size/vox,"package_bytes":package_size,"with_package_bpv":8*(size+package_size)/vox,
             "jpegxl_bpv":8*xl/vox,"old_bpv":8*old/vox,"linear_bpv":8*lin/vox,
             "savings_pct_vs_xl":100*(1-size/xl),"savings_pct_vs_old":100*(1-size/old),
             "wins_vs_xl":sum(r["new_bytes"]<r["jpegxl_bytes"] for r in rows),
             "wins_vs_old":sum(r["new_bytes"]<r["old_grid_bytes"] for r in rows),
             "cases_at_target":sum(r["at_or_below_4_60"] for r in rows),"max_abs_error":0}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    a6=read(ROOT/"outputs/mosmeddata-ct3/summary.json")["stream_bytes"]["candidate"]
    text=["# MosMedData CT-3 无损压缩复评","",
          f"45 卷、{vox:,} 个原始 int16 体素，按总码流位数除以总体素数，新版为 **{8*size/vox:.5f} bpv**。"
          f"4.60 bpv 对应的整字节上限为 {target:,}，实测 {size:,} 字节。"
          f"逐卷有 {summary['cases_at_target']}/45 例达到 4.60 bpv，{summary['wins_vs_xl']}/45 例比同卷 JPEG XL 小。"
          "所有新码流均由独立的解码进程恢复，原始类型、形状和逐体素强度核对通过。","",
          "| 同一批 45 卷 | 完整码流字节 | 位/体素 |","|---|---:|---:|"]
    for label,num in [("新版两层预测＋逐卷小网络",size),("两层宽邻域线性预测",lin),
                       ("上一版四层因果栅格",old),("逐切片无损 JPEG XL",xl),("冻结 A6 C2＋E1",a6)]:
        text.append(f"| {label} | {num:,} | {8*num/vox:.5f} |")
    text+=["",f"与上一版相比节省 {old-size:,} 字节（{summary['savings_pct_vs_old']:.3f}%），"
           f"与 JPEG XL 相比节省 {xl-size:,} 字节（{summary['savings_pct_vs_xl']:.3f}%）。"
           f"计入整份 {package_size:,} 字节的编解码分发包，码率为 {summary['with_package_bpv']:.5f} bpv。"
           "通用运行环境另计。","",
           "保留步长 16 的原始整数栅格锚点，随后重建步长 2 的子网格，再补齐全分辨率。"
           "线性预测使用 126 项邻域特征。编码器在每卷的两个细化层各拟合一个 64→48→32→2 的小网络，"
           "分别预测强度校正量与局部残差尺度，每个网络拟合 3,200 步。"
           "量化后的全部网络参数随卷发送，解码端用整数运算恢复预测值，再用 rANS 残差还原原始有符号 16 位体素。"
           "相对 A6，粗锚点本身采用预测编码，细化扫描方式、局部预测器及残差概率模型均已更换。","",
           "配置在既定 CT-2 开发病例 study_1033、study_1063 上比较，CT-3 沿用此前已评测过的测试队列。"
           "逐卷拟合使用正在编码的原卷，码流计入掩码、头部、系数、网络参数与概率表。"
           "JPEG XL 沿用上次逐卷重新编解码核验的同一份 16 位逐切片对照。两种方法的统计范围均为体素码流，NIfTI 文件头及几何元数据另计。"]
    (OUT/"results.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print(json.dumps(summary))


if __name__=="__main__":
    if sys.argv[1]=="package":
        package()
    else:
        report()
