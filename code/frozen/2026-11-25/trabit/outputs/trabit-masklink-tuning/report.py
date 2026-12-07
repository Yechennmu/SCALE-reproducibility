"""Audit physical streams and write the human-readable paired rate report."""
import json
from pathlib import Path
from statistics import mean

from tuned_codec import HERE, WORK, pilot, np, imagecodecs, MAGIC, group_count, used_columns

def main():
    lock=pilot.read_json(HERE/'protocol.json')
    summary=pilot.read_json(HERE/'official-results.json')
    protected=pilot.read_json(HERE/'protected_validation-results.json')
    baseline=pilot.read_json(pilot.HERE/'official-results.json')
    for filename,expected in lock['inputs'].items():
        assert pilot.digest((HERE/filename).read_bytes())==expected, filename
    assert pilot.digest((pilot.HERE/'official-results.json').read_bytes())==lock['baseline_sha256']
    profile=pilot.read_json(pilot.TRAINED/'selected-profile.json')
    model_path=pilot.TRAINED/profile['checkpoint']
    assert pilot.digest(model_path.read_bytes())==profile['checkpoint_sha256']
    resources=model_path.stat().st_size+(HERE/'range.dll').stat().st_size
    original={r['scan_id']:r for r in baseline['cases']}
    for group in [protected,summary]:
        partition=group['partition']
        manifest=pilot.read_json(pilot.CACHE/('test-data.json' if partition=='official' else 'train-data.json'))
        assert group['protocol_sha256']==pilot.digest((HERE/'protocol.json').read_bytes())
        assert sorted(r['scan_id'] for r in group['cases'])==sorted(lock[partition])
        assert sum(r['voxels'] for r in group['cases'])==group['voxels']
        for row in group['cases']:
            scan=row['scan_id']
            source=np.load(pilot.CACHE/f'{scan:08d}.npy',mmap_mode='r')
            expected=manifest[str(scan)]['voxels_zyx_sha256']
            assert pilot.digest(source)==expected==row['source_sha256']
            for name,record in row['methods'].items():
                stream=(WORK/partition/str(scan)/(name+'.stream')).read_bytes()
                assert len(stream)==record['bytes'] and pilot.digest(stream)==record['stream_sha256']
                assert record['exact'] and record['voxels_sha256']==expected
                assert record['shape']==list(source.shape) and record['dtype']==source.dtype.str
                assert stream.startswith(MAGIC)
                raw=imagecodecs.brotli_decode(stream[len(MAGIC):])
                length=int.from_bytes(raw[:2],'little')
                assert json.loads(raw[2:2+length])==lock['selection'][name]['config']
        for name,metrics in group['summary'].items():
            total=sum(r['methods'][name]['bytes'] for r in group['cases'])
            assert total==metrics['bytes'] and total*8/group['voxels']==metrics['bpv']
            assert group['shared_bytes']==resources
            assert (total+resources)*8/group['voxels']==metrics['with_resources_bpv']
    ext=summary['summary']['extended']
    core=summary['summary']['original_neighborhood']
    old=baseline['summary']['masklink']
    jxl=baseline['summary']['jpegxl']
    cfg=lock['selection']['extended']['config']
    ncoef=group_count(cfg)*len(used_columns(cfg))
    rows=summary['cases']
    enc=mean(r['shared_feature_seconds']+r['methods']['extended']['pack_and_fit_seconds'] for r in rows)
    dec=mean(r['methods']['extended']['decode_seconds'] for r in rows)
    jxl_wins=sum(r['methods']['extended']['bytes']<original[r['scan_id']]['methods']['jpegxl']['bytes'] for r in rows)
    money=old['bytes']-ext['bytes']
    n_slices=sum(r['methods']['extended']['shape'][0] for r in rows)
    ranked=lock['selection']
    rep=f"""# TRABIT 完整体积无损压缩优化

30 例官方测试共 {n_slices:,} 层、{summary['voxels']:,} 个原生 int16 体素。两种候选都按相同病例和体素与上一版配对。新版本均由独立进程解码，60 条官方码流的体素 SHA-256、形状和数据类型均与原始数据一致。

| 方法 | 完整码流字节 | 完整码流 bpv | 共享资源计一次 bpv |
|---|---:|---:|---:|
| 扩展预测邻域 | {ext['bytes']:,} | {ext['bpv']:.6f} | {ext['with_resources_bpv']:.6f} |
| 原预测邻域，重设校正分组和熵模型参数 | {core['bytes']:,} | {core['bpv']:.6f} | {core['with_resources_bpv']:.6f} |
| 上一版 MaskLink | {old['bytes']:,} | {old['bpv']:.6f} | {old['bpv_with_resources']:.6f} |
| 无损 JPEG XL | {jxl['bytes']:,} | {jxl['bpv']:.6f} | {jxl['bpv_with_resources']:.6f} |

扩展版比上一版少 {money:,} 字节（{100*money/old['bytes']:.2f}%），{ext['smaller']}/30 例更小。与 JPEG XL 相比，少 {jxl['bytes']-ext['bytes']:,} 字节（{100*(1-ext['bytes']/jxl['bytes']):.2f}%），{jxl_wins}/30 例更小。扩展版单卷达到 1.90 bpv 的有 {ext['below_190']}/30 例。表内 bpv 按总位数除以总体素数，系数、头部、索引和全部负载均计入码流。

## 模型与速度

M2 主干有 198,274 个 FP32 权重参数，检查点含共享掩码模板，共 {model_path.stat().st_size:,} 字节。新版算术编码 DLL 为 {(HERE/'range.dll').stat().st_size:,} 字节，共享资源合计 {resources:,} 字节。扩展版每卷拟合 {ncoef:,} 个 int16 校正系数，序列化前 {ncoef*2:,} 字节，已压入各卷码流。各方法均排除通用运行时。

Intel Core Ultra 9 275HX 上，6 卷并行，每个工作进程设 2 个 PyTorch 线程。扩展版平均每卷编码 {enc:.2f} 秒，解码 {dec:.2f} 秒，分别合 {1000*enc*len(rows)/n_slices:.2f} 和 {1000*dec*len(rows)/n_slices:.2f} 毫秒/层。编码计入完整扩展特征提取、逐卷拟合和封装，解码计入装载检查点和整卷恢复。每卷均为 176 层，这些数字描述并行批次中的单卷耗时。上一版计时使用 7 卷并行。

## 配置选择与数据范围

在此前指定的 3 例完整验证卷上按实际码流总字节选择配置。原邻域版为 {ranked['original_neighborhood']['bpv']:.6f} bpv，扩展版为 {ranked['extended']['bpv']:.6f} bpv。冻结之后，另 7 例验证卷分别为 {protected['summary']['original_neighborhood']['bpv']:.6f} 和 {protected['summary']['extended']['bpv']:.6f} bpv，14 次独立解码全部通过。官方测试集与上一轮同为这 30 例，上一轮汇总成绩在本轮开始前已知。

两版沿用同一 M2 检查点。原邻域版重新分组拟合校正系数，并细分算术概率上下文。扩展版还使用当前切片已解码的位置和前四张已解码切片，利用上一张切片的局部匹配构造预测特征。解码只用码流、固定权重、共享模板、解码器和此前恢复的数据。

[冻结配置](protocol.json) · [官方逐卷结果](official-results.json) · [另七例复验](protected_validation-results.json) · [整卷编解码入口](run_codec.py) · [评测入口](evaluate_tuned.py)
"""
    (HERE/'report.md').write_text(rep,encoding='utf-8')
    print(rep,flush=True)

if __name__=='__main__':
    main()
