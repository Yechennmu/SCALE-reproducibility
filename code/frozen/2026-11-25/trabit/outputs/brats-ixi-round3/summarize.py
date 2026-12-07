"""Freeze decoder resource identities and independently recount the final paired evidence."""
from data import *
from adapter import config,model_weights,ROUND,vc
from eval_case import folder,modes,panel
import torch
from statistics import mean

def dependencies(ds,arm,subset=None):
    cases=list(dict.fromkeys(c for _,c,_ in jobs(ds,'test')))
    assets={}
    def add(path,kind):
        fingerprint=digest(path.read_bytes())
        if fingerprint in assets:return
        n=0
        if kind=='weights':
            r=torch.load(path,map_location='cpu',weights_only=True)
            n=sum(v.numel() for v in r.get('state_dict',r).values())
        assets[fingerprint]=dict(path=str(path),kind=kind,bytes=path.stat().st_size,parameters=n)
    pairs={(m,s) for c in cases for m,s in modes(ds,c) if subset is None or (subset=='standalone')==s}
    for mode,single in pairs:
        path,expected=model_weights(ds,mode,single,arm)
        if digest(path.read_bytes())!=expected:raise ValueError('Model identity differs')
        add(path,'weights')
    add(config(ds,arm)[1],'weights')
    for path in (ROUND/'stencil.dll',ROUND.parent/'trabit-masklink-tuning/range.dll'):add(path,'library')
    return assets

def freeze(choices,plan):
    from study import confirmation
    payload=dict(algorithm='TRABIT round3 phase-final transferred in stages',plan=plan,selection=choices,
                 sources={name:digest((HERE/name).read_bytes()) for name in
                    ['phase_stream.py','adapter.py','data.py','eval_case.py','train.py','joint.py','study.py','prepare.py',
                     'baseline.py','standalone_canary.py','summarize.py']},
                 reference_sha256=digest((ROUND/'protocol.json').read_bytes()),datasets={})
    for ds,choice in choices.items():
        arm=choice['arm'];case=confirmation(ds)[0]
        cross={k:digest((folder(ds,case,arm)/(k+'.json')).read_bytes()) for k in ('cuda-cpu','cpu-cuda')}
        payload['datasets'][ds]=dict(test=jobs(ds,'test'),resources=dependencies(ds,arm),
                                     confirmation=confirmation(ds),checked_on=case,cross_device=cross,
                                     references={'t1':[None,None],'t1ce':[None,None],'t2':['t1',None],'flair':['t1','t2']}
                                     if ds=='brats' else {'T2':[None,None],'PD':[None,'T2'],'standalone':[None,None]})
    payload['standalone_cross_validation_sha']=digest((HERE/'standalone-canary.json').read_bytes())
    path=HERE/'frozen-test-protocol.json'
    if path.exists() and read(path)!=json.loads(json.dumps(payload)):raise ValueError('Frozen test protocol differs')
    save(path,payload)

def development_table(ds,lock):
    selected=lock['selection'][ds]
    arm=selected['arm']
    stages=[('检查点选择',lock['plan']['selection'][ds],['source',*selected['scores']]),
            ('独立开发病例复验',lock['datasets'][ds]['confirmation'],selected.get('confirmation_arms',[arm]))]
    lines=[]
    for stage,cases,arms in stages:
        baseline_bytes=sum(read(WORK/'jpegxl'/ds/c/(m+'.json'))['bytes'] for c in cases for m in MODES[ds])
        for method in arms:
            rows=[read(folder(ds,c,method)/'cuda-cuda.json') for c in cases]
            if not all(r['exact'] for r in rows):
                raise ValueError('Missing exact development reconstruction')
            size=sum(r['bytes'] for r in rows)
            voxels=sum(r['voxels'] for r in rows)
            count=sum(len(r['decoded']) for r in rows)
            lines.append(f'| {ds.upper()} | {stage} | {method} | {len(cases)} | {count} | {8*size/voxels:.6f} | {8*baseline_bytes/voxels:.6f} |')
    return lines

def summarize_rows(rows,resources,linked=True):
    vox=sum(r['voxels'] for r in rows);size=sum(r['bytes'] for r in rows);jl=sum(r['jpegxl'] for r in rows)
    charge=sum(r['bytes'] for r in resources.values())
    grids={}
    for r in rows:
        if linked and r['case'] in grids and grids[r['case']]!=r['voxels']:raise ValueError('Grid mismatch')
        grids[r['case']]=r['voxels']
    grid=sum(grids.values())
    return dict(subjects=len(grids),volumes=len(rows),bytes=size,voxels=vox,stored_bpv=8*size/vox,
                joint_bpv=8*size/grid if linked else None,jpegxl_bytes=jl,jpegxl_stored_bpv=8*jl/vox,
                jpegxl_joint_bpv=8*jl/grid if linked else None,saved_percent=100*(1-size/jl),
                inclusive_bpv=8*(size+charge)/vox,resources=charge,exact=sum(r['exact'] for r in rows),
                encode_seconds=sum(r['encode_seconds'] for r in rows),decode_seconds=sum(r['decode_seconds'] for r in rows))
def report():
    lock=read(HERE/'frozen-test-protocol.json');out={};allrows=[]
    for ds in MODES:
        arm=lock['selection'][ds]['arm']; records=[]
        for fp,res in lock['datasets'][ds]['resources'].items():
            if digest(Path(res['path']).read_bytes())!=fp:raise ValueError('Resource changed')
        for _,case,mode in jobs(ds,'test'):
            directory=folder(ds,case,arm);rec=read(directory/'cuda-cuda.json')
            e,d=rec['encoded'][mode],rec['decoded'][mode]
            j=read(WORK/'jpegxl'/ds/case/(mode+'.json'))
            a=load_volume(ds,case,mode)
            if not (digest(a)==e['source_sha']==d['voxels_sha']==j['source_sha'] and
                    digest((directory/(mode+'.cuda.stream')).read_bytes())==e['sha']==d['sha'] and
                    e['shape']==d['shape']==list(a.shape) and e['dtype']==d['dtype']==a.dtype.str and
                    (directory/(mode+'.cuda.stream')).stat().st_size==e['bytes'] and j['exact'] and
                    Path(j['path']).stat().st_size==j['bytes'] and digest(Path(j['path']).read_bytes())==j['stream_sha']):
                raise ValueError(f'Final audit mismatch for {ds}/{case}/{mode}')
            records.append(dict(dataset=ds,case=case,mode=mode,voxels=e['voxels'],shape=e['shape'],dtype=e['dtype'],
                                source_sha=e['source_sha'],bytes=e['bytes'],sha=e['sha'],jpegxl=j['bytes'],exact=True,
                                mask_bytes=e['mask_bytes'],float_residual_bytes=e['float_residual_bytes'],
                                encode_seconds=e['seconds'],decode_seconds=d['seconds']))
        assets=lock['datasets'][ds]['resources']
        out[ds]=dict(summary=summarize_rows(records,assets,linked=ds=='brats'),resources=assets,
                     weights_bytes=sum(r['bytes'] for r in assets.values() if r['kind']=='weights'),
                     parameters=sum(r['parameters'] for r in assets.values()),
                     modalities={m:summarize_rows([r for r in records if r['mode']==m],{},True) for m in MODES[ds]})
        if ds=='ixi':
            paired=set(partitions()[ds]['test'])
            out[ds]['paired']=summarize_rows([r for r in records if r['case'] in paired],dependencies(ds,arm,'paired'))
            out[ds]['standalone']=summarize_rows([r for r in records if r['case'] not in paired],dependencies(ds,arm,'standalone'),False)
        allrows+=records
    save(HERE/'test-volumes.json',allrows);save(HERE/'test-summary.json',out)
    lines=['# BraTS and IXI complete-volume evaluation','',
           '| Cohort | Volumes | Full-stream bpv per stored voxel | JPEG XL | Full-stream joint bpv | Including shared resources per stored voxel |',
           '|---|---:|---:|---:|---:|---:|']
    for name,r in [('BraTS four sequences',out['brats']['summary']),('IXI T2 + PD',out['ixi']['paired']),('IXI additional single sequences',out['ixi']['standalone'])]:
        joint='—' if r['joint_bpv'] is None else f"{r['joint_bpv']:.6f}"
        lines.append(f"| {name} | {r['volumes']} | {r['stored_bpv']:.6f} | {r['jpegxl_stored_bpv']:.6f} | {joint} | {r['inclusive_bpv']:.6f} |")
    lines+=['','Rates include physical headers, support masks, correction tables, rounding information, and any dtype-restoration payloads. Shared resources include each distinct neural checkpoint and the two native decoder libraries once per stated cohort. NIfTI metadata and the general runtime are excluded.','']
    for ds in MODES:
        lines.append(f"{ds.upper()} uses {out[ds]['parameters']:,} distinct shared neural parameters and {out[ds]['weights_bytes']:,} checkpoint bytes across its evaluated configurations.")
    lines+=['','## 开发集整卷对照','',
            '各数据集用 3 例选检查点，再用另 3 例确认。source 使用 TRABIT 主干和校正权重，zero 使用数据集原 M2 和冻结的 TRABIT 校正权重，cal 后的数字为冻结 M2 时训练校正网络的步数。表中 bpv 的分母为所有已存储体素数。','',
            '| 数据集 | 用途 | 检查点 | 病例数 | 卷数 | 完整码流 bpv | 配对 JPEG XL bpv |',
            '|---|---|---|---:|---:|---:|---:|']
    for ds in MODES:
        lines.extend(development_table(ds,lock))
    lines+=['','## 正式测试的 GPU 耗时和模型大小','',
            '时间为 GPU 模式下每卷编解码的实测经过时间，包含 CPU 端的逐卷拟合、算术编码或解码等步骤。合计时间逐卷相加，并行运行的卷分别计时。检查点和解码库按文件内容去重。','',
            '| 数据集 | 检查点 | 无损校验卷数 | 编码合计（秒） | 解码合计（秒） | 编码秒/卷 | 解码秒/卷 | 参数量 | 检查点字节 | 解码库字节 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for ds in MODES:
        group=out[ds]
        result=group['summary']
        count=result['volumes']
        enc=result['encode_seconds']
        dec=result['decode_seconds']
        weights=group['weights_bytes']
        lines.append(f"| {ds.upper()} | {lock['selection'][ds]['arm']} | {result['exact']}/{count} | {enc:.1f} | {dec:.1f} | {enc/count:.2f} | {dec/count:.2f} | {group['parameters']:,} | {weights:,} | {result['resources']-weights:,} |")
    lines+=['','[Subject partitions, checkpoints and CPU/GPU validations](frozen-test-protocol.json) · [Per-volume measurements](test-volumes.json) · [Per-modality measurements](test-summary.json)']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
