"""Independently recount all streams, inspect model tensors, and write the final paired report."""
from volume_codec import *
from statistics import mean
import hashlib
def audit():
    lock=pilot.read_json(HERE/'protocol.json')
    protocol=pilot.digest((HERE/'protocol.json').read_bytes())
    for file,digest in lock['files'].items(): assert pilot.digest((HERE/file).read_bytes())==digest
    source_split=pilot.read_json(pilot.CACHE/'split.json')
    assert len(source_split['train'])==60 and set(source_split['test']).isdisjoint(source_split['train']+source_split['validation'])
    for partition in ('official','protected_validation'):
        dataset=pilot.read_json(HERE/(partition+'-results.json'))
        assert dataset['protocol_sha256']==protocol
        assert {row['scan'] for row in dataset['cases']}==set(lock[partition])
        total=vox=0
        for row in dataset['cases']:
            folder=WORK/partition/str(row['scan'])
            payload=(folder/'gpu.stream').read_bytes()
            assert pilot.digest(payload)==row['stream_sha256'] and len(payload)==row['bytes']
            source=np.load(pilot.CACHE/f"{row['scan']:08d}.npy",mmap_mode='r')
            gpu=pilot.read_json(folder/'gpu_decode_gpu.json')
            assert pilot.digest(source)==gpu['voxel_sha256']==row['source_sha256'] and gpu['shape']==list(source.shape) and gpu['dtype']==source.dtype.str
            assert gpu['stream_sha256']==row['stream_sha256']
            if 'timing' in row:
                other=pilot.read_json(folder/'gpu_decode_cpu.json')
                assert other['voxel_sha256']==gpu['voxel_sha256']
                assert other['stream_sha256']==pilot.digest((folder/'cpu.stream').read_bytes())
            raw=Reader(imagecodecs.brotli_decode(payload[len(MAGIC):]))
            header=json.loads(bytes(raw.packet()))
            assert header['config']==lock['config'] and header['checkpoint']==lock['m2_sha256']
            coeffbytes=len(raw.packet())
            assert coeffbytes==2*18*2*(1+len(lock['config']['edges']))*header['width']
            total+=len(payload);vox+=source.size
        assert total==dataset['summary']['bytes'] and total*8/vox==dataset['summary']['bpv']
        assert dataset['summary']['exact']==len(lock[partition])
    official=pilot.read_json(HERE/'official-results.json')
    val=pilot.read_json(HERE/'protected_validation-results.json')['summary']
    t=pilot.read_json(HERE/'timing.json')
    timing=t['mean_seconds']
    s=official['summary']; r=official['resources']
    m2=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    weights=torch.load(HERE/lock['config']['calibrator'],map_location='cpu',weights_only=True)
    n1=sum(v.numel() for v in m2['state_dict'].values())
    n2=sum(v.numel() for v in weights.values())
    model_bytes=r[CHECKPOINT.name]+r[lock['config']['calibrator']]
    old=pilot.read_json(PREV/'official-results.json')['summary']['extended']
    jxl=pilot.read_json(pilot.HERE/'official-results.json')['summary']['jpegxl']
    ce,cd,ge,gd=(timing[k] for k in ('cpu_encode','cpu_decode','gpu_encode','gpu_decode'))
    rep=f"""# TRABIT 无损压缩第三轮评测

在既有官方 30 例上，GPU 编码的完整码流为 **{s['bpv']:.6f} bpv**。30 例共有 {s['voxels']:,} 个体素和 5,280 层。完整码流含逐卷系数、数值舍入信息、头部及所有编码负载。

| 方法 | 完整码流字节 | 完整码流 bpv | 共享资源计一次 bpv |
|---|---:|---:|---:|
| M2、学习校正网络和同阶段因果预测 | {s['bytes']:,} | {s['bpv']:.6f} | {s['bpv_with_resources']:.6f} |
| 上一轮扩展邻域 MaskLink | {old['bytes']:,} | {old['bpv']:.6f} | {old['with_resources_bpv']:.6f} |
| 无损 JPEG XL | {jxl['bytes']:,} | {jxl['bpv']:.6f} | {jxl['bpv_with_resources']:.6f} |

本轮相对上一轮少 {s['saved_vs_previous']:,} 字节（{100*s['saved_vs_previous']/old['bytes']:.2f}%），{s['wins_vs_previous']}/30 例码流更小。相对 JPEG XL 少 {s['saved_vs_jxl']:,} 字节（{100*s['saved_vs_jxl']/jxl['bytes']:.2f}%）。{s['below_target']}/30 例单卷低于 1.85 bpv。

## GPU 与 CPU 完整体积计时

Intel Core Ultra 9 275HX 与 {lock['gpu']} 使用相同的三个 176 层体积（{', '.join(map(str,t['cases']))}）。每次只运行一个编解码进程，PyTorch 使用两个 CPU 线程，均在模型装载和预热后计时。编码包含特征提取、预测、逐卷拟合、算术编码、舍入信息和最终封装。解码包含解包、预测、算术解码及体素重建。文件读写和进程创建不在计时区间内。每种条件每例计时一次。

| 每卷平均 | CPU 秒 | GPU 秒 | CPU/GPU | GPU 毫秒/层 |
|---|---:|---:|---:|---:|
| 编码 | {ce['seconds']:.2f} | {ge['seconds']:.2f} | {ce['seconds']/ge['seconds']:.2f}× | {ge['seconds']*1000/176:.2f} |
| 解码 | {cd['seconds']:.2f} | {gd['seconds']:.2f} | {cd['seconds']/gd['seconds']:.2f}× | {gd['seconds']*1000/176:.2f} |
| 编码中的神经网络推理及传输 | {ce['model_seconds']:.2f} | {ge['model_seconds']:.2f} | {ce['model_seconds']/ge['model_seconds']:.2f}× | {ge['model_seconds']*1000/176:.2f} |
| 解码中的神经网络推理及传输 | {cd['model_seconds']:.2f} | {gd['model_seconds']:.2f} | {cd['model_seconds']/gd['model_seconds']:.2f}× | {gd['model_seconds']*1000/176:.2f} |

在 GPU 版本中，两个神经网络运行在 CUDA 上。邻域特征提取、逐卷线性系数拟合和算术编解码继续在 CPU 上执行。GPU 端结果复制回 CPU 时同步，耗时已计入。CPU 和 GPU 的解码时间来自完全相同的 GPU 码流。

## 模型大小及验证

M2 主干有 {n1:,} 个参数，新校正网络有 {n2:,} 个参数，共 **{n1+n2:,} 个参数**。两份检查点含共享掩码模板，共 **{model_bytes:,} 字节（{model_bytes/2**20:.3f} MiB）**。校正网络权重以 FP16 存储，推理时用 FP32。每卷线性系数表含 {coeffbytes//2:,} 个 int16 项，压缩前 {coeffbytes:,} 字节，计入对应码流。计费另含算术编码和邻域计算两个 DLL，一次性资源合计 {sum(r.values()):,} 字节，排除通用运行环境。

新增校正网络使用 60 例训练卷，以已恢复的二维位置和邻层信息预测强度及残差尺度。配置按 3 例完整验证卷的实体字节数选定，冻结时为 {lock['validation_bpv'][lock['selection']]:.6f} bpv。另外 7 例验证卷为 {val['bpv']:.6f} bpv。官方 30 例沿用此前的测试集，上一轮汇总代码率在本轮开始前已知。官方及 7 例验证卷均用独立 GPU 进程解码 GPU 码流，逐卷体素 SHA-256、形状和类型与原始数据一致。计时三例额外完成了 CPU 编码、GPU 解码及 GPU 编码、CPU 解码的双向验证。

[冻结配置](protocol.json) · [官方逐例结果](official-results.json) · [计时数据](timing.json) · [七例验证](protected_validation-results.json) · [整卷编解码命令入口](run_codec.py)
"""
    (HERE/'report.md').write_text(rep,encoding='utf-8')
    print(rep)
if __name__=='__main__':audit()
