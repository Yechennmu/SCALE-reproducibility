from hashlib import sha256
import os
from pathlib import Path
import csv
import json
from zipfile import ZipFile, ZIP_DEFLATED
from bench_ct_lattice import ROOT, plan

RUN=ROOT/"ct-lattice-scale"
OUT=ROOT.parent/"outputs/mosmeddata-ct-grid"


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen=json.loads((RUN/"freeze.json").read_text(encoding="utf-8-sig"))
    for row in frozen:
        assert sha256((ROOT/row["file"]).read_bytes()).hexdigest()==row["sha256"]
    jpeg={r["case"]:r for r in json.loads((RUN/"jpegxl-proof.json").read_text())}
    cohort=plan("test")
    assert len(cohort)==len(jpeg)==45
    rows=[]
    for job in cohort:
        case=job["case"]
        d=RUN/"test"/case
        row=json.loads((d/"proof.json").read_text())
        assert row["exact"] and jpeg[case]["exact"]
        assert all(row[k]==v for k,v in job.items())
        assert row["jpegxl_bytes"]==jpeg[case]["bytes"]
        assert row["bytes"]==sum(row["parts"])==(d/"volume.stream").stat().st_size
        assert row["stream_sha256"]==sha256((d/"volume.stream").read_bytes()).hexdigest()
        rows.append({"case":case,"voxels":row["voxels"],"ct_grid_bytes":row["bytes"],
                     "jpegxl_bytes":row["jpegxl_bytes"],"prior_raster_bytes":row["previous_bytes"],
                     "saving_bytes":row["jpegxl_bytes"]-row["bytes"],
                     "saving_pct":100*(1-row["bytes"]/row["jpegxl_bytes"]),
                     "ct_grid_bpv":8*row["bytes"]/row["voxels"],
                     "jpegxl_bpv":8*row["jpegxl_bytes"]/row["voxels"],
                     "exact":True,"source_sha256":row["source_sha256"],
                     "ct_grid_sha256":row["stream_sha256"],"jpegxl_sha256":jpeg[case]["sha256"]})
    with (OUT/"volumes.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    package=OUT/"ct-grid-codec.zip"
    with ZipFile(package,"w",compression=ZIP_DEFLATED) as archive:
        for name in ("ct_grid_cli.py","ct_lattice.py","ct_refine.dll","ct_refine.c","mosmed_anchor.c","build_ct_refine.cmd"):
            archive.write(ROOT/name,name)
        archive.write(RUN/"freeze.json","benchmark-freeze.json")
        archive.writestr("README.txt",
            "MosMedData CT signed-16 lattice codec, Windows x64.\n"
            "Requires Python 3, numpy and zstandard. Test environment used Windows x64 Python 3.10.\n"
            "Input array is NPY, signed little-endian int16, dimensions Z,Y,X.\n"
            "python ct_grid_cli.py encode volume.npy volume.ctgrid\n"
            "python ct_grid_cli.py decode volume.ctgrid restored.npy\n"
            "To obtain the native array from a NIfTI file with nibabel, use\n"
            "np.ascontiguousarray(nib.load(path).dataobj.get_unscaled().transpose(2,1,0)).\n"
            "The stream carries voxel data, shape, coefficients and entropy distributions.\n")
    size=sum(r["ct_grid_bytes"] for r in rows)
    xl=sum(r["jpegxl_bytes"] for r in rows)
    prev=sum(r["prior_raster_bytes"] for r in rows)
    vox=sum(r["voxels"] for r in rows)
    wins=sum(r["saving_bytes"]>0 for r in rows)
    losses=[r for r in rows if r["saving_bytes"]<0]
    dev=[]
    for j in plan("dev"):
        a=json.loads((ROOT/"ct-lattice/dev"/j["case"]/"proof.json").read_text())
        b=json.loads((RUN/"dev"/j["case"]/"proof.json").read_text())
        assert a["exact"] and b["exact"] and a["jpegxl_bytes"]==b["jpegxl_bytes"]
        dev.append([j["case"],a["bytes"],b["bytes"],b["jpegxl_bytes"]])
    text=["# MosMedData CT-3 无损压缩复评","",
          f"在原测试队列的 45 卷上，四层因果栅格编码的完整体素码流比逐切片无损 JPEG XL 少 "
          f"**{xl-size:,} 字节（{100*(1-size/xl):.3f}%）**，逐卷 {wins} 胜、{len(losses)} 负。"
          f"独立解码进程将全部 {vox:,} 个体素还原为原始有符号 16 位整数，最大绝对误差为 0。","",
          "| 方法 | 完整码流字节 | 位/体素 |","|---|---:|---:|",
          f"| 四层因果栅格编码 | {size:,} | {8*size/vox:.5f} |",
          f"| 逐切片无损 JPEG XL | {xl:,} | {8*xl/vox:.5f} |",
          f"| 上一版，仅迁移粗层锚点 | {prev:,} | {8*prev/vox:.5f} |","",
          "## 方法与比较口径","",
          "步长 16 的粗锚点保留上一版的栅格预测。随后在步长 8、4、2、1 各层，"
          "先放回已经重建的偶行偶列，再按行扫描剩余体素，利用已知粗网格、当前切片已恢复的邻居及上一切片预测整数强度。"
          "四层均采用逐卷拟合的统计预测器，使用局部梯度和已解码残差估计尺度，再用 rANS 编码有符号残差。"
          "本版使用独立的 CPU 编解码器，替换了 A6 的神经细化路径。模型选择使用两卷 CT-2 开发数据。","",
          "测试沿用此前已评测的 45 卷 CT-3。两种方法都对 NIfTI 存储域的同一 int16 数组编码，核对原始形状、类型及每一个体素。"
          "完整码流计入尺寸、支撑掩码、逐卷预测与尺度系数、概率表和各层包头。"
          "JPEG XL 沿用原函数，每个轴向切片可逆平移到 uint16，以 16 位无损模式单独压缩，计入容器头和逐片长度。"
          "本轮重新编码、解码全部 JPEG XL 对照并核对既有码流长度。NIfTI 文件头与空间元数据在两者计量范围之外。","",
          f"将 {package.stat().st_size:,} 字节的整个编解码分发包一次性加到新码流上，摊销后为 "
          f"{8*(size+package.stat().st_size)/vox:.5f} bpv。Python、NumPy 及通用压缩库按运行环境另计。","",
          "## 两卷开发对照","",
          "| 开发病例 | 简单尺度估计（字节） | 拟合局部尺度（字节） | JPEG XL（字节） |",
          "|---|---:|---:|---:|"]
    text.extend(f"| {c} | {a:,} | {b:,} | {j:,} |" for c,a,b,j in dev)
    if losses:
        text.extend(["","## JPEG XL 更小的病例",""])
        text.extend(f"- {r['case']} 的新版码流多 {-r['saving_bytes']:,} 字节（{-r['saving_pct']:.3f}%）。" for r in losses)
    (OUT/"results.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print("\n".join(text[:10]))


if __name__=="__main__":
    main()
