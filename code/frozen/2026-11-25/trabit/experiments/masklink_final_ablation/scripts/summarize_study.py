"""Derive subject-paired statistics and byte ledgers from independently verified streams."""
from collections import defaultdict
from math import sqrt
import csv
import io
from statistics import median,mean

from run_study import *

TABLES=STUDY/'tables'
RESULTS=STUDY/'results'


def csv_out(name,rows,folder=TABLES):
    rows=list(rows)
    if not rows:
        return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    (folder/name).write_text(buf.getvalue(),encoding='utf-8',newline='')


def bpv(row):
    return 8*row['physical_bytes']/sum(row['voxels'].values())


def rate_group(rows):
    size=sum(r['physical_bytes'] for r in rows)
    vox=sum(sum(r['voxels'].values()) for r in rows)
    distinct={a['sha256']:dict(a,kind=k) for r in rows for assets_ in r['assets'].values() for k,a in assets_.items()}
    level2=sum(a['bytes'] for a in distinct.values() if not a['kind'].endswith('dll'))
    level3=sum(a['bytes'] for a in distinct.values())
    times=[sum(x['seconds'] for x in r['exact'].values()) for r in rows]
    encode_times=[r['encode_seconds'] for r in rows if r['encode_seconds'] is not None]
    return dict(cases=len(rows),volumes=sum(len(r['voxels']) for r in rows),bytes=size,voxels=vox,
                bpv=8*size/vox,case_mean_bpv=mean(map(bpv,rows)),median_bpv=median(map(bpv,rows)),
                level2_resources=level2,level3_incremental_resources=level3,
                level2_bpv=8*(size+level2)/vox,level3_incremental_bpv=8*(size+level3)/vox,
                parameters=sum(parameters(a['path']) for a in distinct.values() if a['kind'] in ('m2','calibrator')),
                encode_seconds_per_case=mean(encode_times) if encode_times else None,
                decode_seconds_per_case=mean(times),
                adaptation_raw_bytes_per_case=mean(sum(l['coefficient_raw_bytes'] for l in r['ledger'].values()) for r in rows))


from functools import lru_cache
@lru_cache
def parameters(path):
    r=torch.load(path,map_location='cpu',weights_only=True)
    return sum(x.numel() for x in r.get('state_dict',r).values() if isinstance(x,torch.Tensor))


def paired(group,settings,sign):
    rows=group[0]
    common=set.intersection(*(set(a) for a in group))
    subjects=sorted(common,key=str)
    if not subjects:
        return None
    size=np.array([[rows[c]['physical_bytes'] for c in subjects] for rows in group],'i8')
    vox=np.array([sum(rows[c]['voxels'].values()) for c in subjects],'i8')
    for rows in group:
        if any(sum(rows[c]['voxels'].values())!=v for c,v in zip(subjects,vox)):
            raise ValueError('Paired volume size differs')
    differences=np.asarray(sign)@size
    delta=8*differences/vox
    rng=np.random.default_rng(settings['bootstrap_seed'])
    draw=rng.integers(len(subjects),size=(settings['bootstrap_draws'],len(subjects)))
    boot=8*differences[draw].sum(1)/vox[draw].sum(1)
    low,high=np.quantile(boot,[.025,.975])
    case=[dict(case=c,delta_bpv=d,delta_bytes=int(b)) for c,d,b in zip(subjects,delta,differences)]
    row=dict(cases=len(subjects),weighted_delta_bpv=8*differences.sum()/vox.sum(),mean_delta_bpv=delta.mean(),
             median_delta_bpv=np.median(delta),weighted_ci_lower=low,weighted_ci_upper=high,
             win=int((differences>0).sum()),tie=int((differences==0).sum()),loss=int((differences<0).sum()))
    if len(group)==2:
        row['relative_savings']=float(differences.sum()/size[0].sum())
        relative=differences[draw].sum(1)/size[0,draw].sum(1)
        row['relative_ci_lower'],row['relative_ci_upper']=np.quantile(relative,[.025,.975])
    return row,case


def tabulate_experiments(groups,settings):
    # Improvements use positive savings. Interactions use the stated factorial contrast.
    comparisons={
        'A': [('A0','A1'),('A1','A2'),('A2','A3'),('A3','A4'),('A5','A4'),('A5','A3'),
              ('A5','A6'),('A6','A4'),('A3','A6'),('A3','A6','A5','A4')],
        'B': [('B00','B10'),('B00','B01'),('B00','B11'),('B10','B01','B00','B11')],
        'C': [('C00','C10'),('C00','C01'),('C10','C11'),('C01','C11'),('C10','C01','C00','C11'),
              ('C01','C20'),('C20','C11'),('C-pool','C11'),('C-final-noadapt','C-final'),('C-final-static','C-final'),
              ('C-final-no-update','C-final')],
        'D': [('D0','D1'),('D1','D2'),('D2','D3'),('D0','D3')],
        'E': [('E0','E1'),('E1','E2'),('E3','E2'),('E3','A6')],
        'F': [('F0','F1'),('F1','F2'),('F2','F4'),('F2','A4')],
        'G': [('G0','G1'),('G1','G2'),('G2','G3'),('G-noscale','G3'),('G-nostructure','G3'),('G-noactivity','G3')],
    }
    stats=[]
    details=[]
    for experiment,matrix in comparisons.items():
        for names in matrix:
            output=paired([groups.get((n,0),{}) for n in names],settings,[1,-1] if len(names)==2 else [1,1,-1,-1])
            if output is None:
                continue
            result,per_case=output
            key=dict(experiment=experiment,comparison=' / '.join(names),kind='pair' if len(names)==2 else 'interaction')
            stats.append(dict(**key,**result))
            details.extend(dict(**key,**r) for r in per_case)
    csv_out('paired_bootstrap.csv',stats)
    csv_out('paired_per_case.csv',details)
    csv_out('ablation_B_interaction.csv',(r for r in (*stats,*details) if r['experiment']=='B' and r['kind']=='interaction'))
    return stats


def frozen_reference_data():
    """Copy the physically matched transfer cohorts and historical device timing."""
    frozen=read(DOMAINS/'frozen-test-protocol.json')
    work=ROOT/'work/brats-ixi-round3'
    records=[]
    log=[]
    shared=[]
    for ds in ('brats','ixi'):
        cases=frozen['plan']['selection'][ds]
        for arm in ('source','zero','cal3600','cal10800','joint-cal10800'):
            files=[work/'cases'/ds/arm/c/'cuda-cuda.json' for c in cases]
            if not all(p.exists() for p in files):
                continue
            rows=list(map(read,files))
            assert all(r['exact'] for r in rows)
            vox=sum(r['voxels'] for r in rows)
            size=sum(r['bytes'] for r in rows)
            jpeg=sum(read(work/'jpegxl'/ds/c/(m+'.json'))['bytes'] for c in cases for m in SERIES[ds])
            records.append(dict(dataset=ds,config=arm,subjects=len(rows),volumes=sum(len(r['encoded']) for r in rows),
                                physical_bpv=8*size/vox,jpegxl_bpv=8*jpeg/vox,physical_bytes=size,voxels=vox,
                                instance_adaptation=True,definition='target-domain neural weights unchanged' if arm in ('source','zero') else 'target-domain calibration training'))
        for row in read(DOMAINS/f'{ds}-cal10800.json')['log']:
            log.append(dict(dataset=ds,**row))
        for sha,asset in frozen['datasets'][ds]['resources'].items():
            shared.append(dict(dataset=ds,sha256=sha,**asset))
    csv_out('ablation_I_transfer.csv',records)
    csv_out('ablation_I_training_curve.csv',log)
    csv_out('ablation_I_shared_model_assets.csv',shared)
    timing=read(TRABIT/'timing.json')
    rows=[dict(dataset='TRABIT',origin='original 3-case device benchmark',configuration='frozen',
               device_mode=label,cases=len(timing['cases']),**values) for label,values in timing['mean_seconds'].items()]
    csv_out('frozen_device_timing.csv',rows)


def write_claims(stats,groups,settings):
    definitions=[
        ('M2 的预测价值','A0 / A1',10,'与相同 MED 和 Rice 路径内的 M2 插入比较。'),
        ('强度头的物理码率贡献','B00 / B10',10,'冻结双头网络的推理干预。'),
        ('尺度头的物理码率贡献','B00 / B01',10,'几何尺度索引对照。'),
        ('双头交互','B10 / B01 / B00 / B11',10,'正交互代表联合节省超过两个单独节省之和。'),
        ('逐卷适配下增加 M2 的物理收益','A5 / A3',10,'从纯统计配置增加 M2，计入舍入提示。'),
        ('双头校正与 M2 的额外收益','A6 / A4',10,'两组各自拟合逐卷系数，双头权重一致。'),
        ('逐卷适配相对固定全局适配','C20 / C11',12,'全局表来自独立的训练病例。'),
        ('跨帧概率计数延续','G2 / G3',12,'单帧编码区间都重新初始化。'),
        ('跨序列预测的净收益','D2 / D3',12,'相同并集支撑，干预冻结参考槽。'),
        ('共享支撑的文件节省','D1 / D2',12,'比较相同支撑重复写入与共享写入。'),
        ('分层预测与加宽 M2','E3 / E2',10,'参数量接近，训练过程和输出能力有差别。'),
        ('四层历史与两层历史','F2 / F4',10,'追加显式统计特征，保留冻结网络输入形状。'),
    ]
    statmap={r['comparison']:r for r in stats}
    lines=['# 论文主张与证据','','| 主张 | 配对记录 | 结果范围 | 可核验的解释 |',
           '|---|---|---|---|']
    for claim,comparison,count,scope in definitions:
        row=statmap.get(comparison)
        if row is None:
            evidence='待生成'
        elif row['cases']<count:
            evidence=f"已完成 {row['cases']}/{count} 例"
        else:
            low,high=row['weighted_ci_lower'],row['weighted_ci_upper']
            direction='支持正向改善' if low>0 else '支持反向差异' if high<0 else '区间跨零或触及零'
            evidence=f"{row['weighted_delta_bpv']:.6f} bpv，95% 区间 [{low:.6f}, {high:.6f}]，{direction}"
        lines.append(f'| {claim} | {comparison} | {evidence} | {scope} |')
    lines.extend([
        '| 目标域神经权重迁移 | I0 / I1 / I2 | 已完成，每数据集 3 例 | 使用同开发病例，保留计费的逐卷拟合。 |',
        '| 共享资源的摊销 | 归档资源曲线 | 正式完整队列 | 末端实测规模外使用平均卷负载外推。 |',
        '| 无损体素恢复 | 独立解码记录 | 实验文件逐卷核验 | 比较体素位模式、形状、数据类型和哈希。 |',
        '', '[配对统计](../tables/paired_bootstrap.csv) · [迁移](../tables/ablation_I_transfer.csv) · [资源摊销](../tables/resource_amortization.csv) · [逐卷无损](../tables/exactness_audit.csv)'])
    (STUDY/'reports/claim_evidence_matrix.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def body():
    settings=freeze_cases()
    freeze=official_audit()
    frozen_reference_data()
    groups=defaultdict(dict)
    exact=[]; ledger=[]; residual=[]; ranks=[]; probabilities=[]; scale=[]; coefficients=[]
    runtime=[]; assets_=[]; supports=[]
    for p in sorted((RESULTS/'test').glob('*/*.json')):
        row=read(p)
        case=row['case']
        tag=row['tag']
        seed=dict(dataset=row['dataset'],config=tag,case=case,sequences=row['n'])
        if not all(digest(Path(f['path']))==f['sha256'] for f in row['streams']):
            raise ValueError(f'Physical stream identity changed: {p}')
        groups[(tag,row['n'])][case]=row
        for mode,check in row['exact'].items():
            ctx=dict(**seed,mode=mode)
            assert check['shape_match'] and check['dtype_match'] and check['mismatch_count']==0 and check['max_abs_error']==0.
            exact.append(dict(**ctx,**check,bitstream_sha256=' '.join(f['sha256'] for f in row['streams'])))
            book=row['ledger'][mode].copy()
            events=book.pop('probability_events',None)
            timings=book.pop('timings',{})
            ledger.append(dict(**ctx,**book,case_physical_bytes=row['physical_bytes'],
                               constituent_is_independent=row['config']['support']!='shared',
                               shared_mask_bytes=row.get('joint_mask_bytes',0)))
            runtime.append(dict(**ctx,m2_seconds=timings.get('m2'),calibrator_seconds=timings.get('calibrator'),
                               features_seconds=timings.get('features'),scale_seconds=timings.get('scale'),
                               decode_seconds=check['seconds'],
                               cache_reused=row['caches'][mode]['reused'],
                               **{k:v for k,v in book.items() if k.endswith('seconds')}))
            if events:
                probabilities.extend(dict(**ctx,**ev,mean_event_bits=ev['bits']/ev['events'] if ev['events'] else None)
                                     for ev in events)
            metric=row['metrics'][mode]
            if metric:
                residual.extend(dict(**ctx,**r) for r in metric['residual'])
                ranks.extend(dict(**ctx,exponent=i,count=n,mapped_zero=metric['zero_mapped'],rank_le3=metric['rank_le3'])
                             for i,n in enumerate(metric['rank']))
                for kind,bins in zip(('geometric','used'),metric['scale']):
                    scale.extend(dict(**ctx,index=i,kind=kind,count=n,mae=a/n,rmse=sqrt(q/n))
                                 for i,(n,a,q) in enumerate(bins) if n)
            for kind,asset in row['assets'][mode].items():
                assets_.append(dict(**ctx,kind=kind,**asset))
            if mode in row['coefficients']:
                coefficients.append(dict(**ctx,integer_table=json.dumps(row['coefficients'][mode],separators=(',',':')),
                                         divisor=128,raw_bytes=book['coefficient_raw_bytes']))
            if row['dataset']=='brats':
                supports.append(dict(**ctx,coded_mask_bytes=book['mask_bytes'],shared_mask_bytes=row.get('joint_mask_bytes',0),
                                  nonzero=row['overlap'][mode],voxels=row['voxels'][mode],
                                  intersection=row['overlap'].get('intersection'),union=row['overlap'].get('union'),
                                  intensity_bytes=book['entropy_bytes']))
    for alias,original in ALIASES.items():
        groups[alias,0]=groups[original,0]

    allrates=[dict(config=t,sequences=n,**rate_group(rows.values()))
              for (t,n),rows in sorted(groups.items()) if rows]
    by_case=[dict(config=t,sequences=n,dataset=r['dataset'],case=c,bytes=r['physical_bytes'],
                  voxels=sum(r['voxels'].values()),bpv=bpv(r)) for (t,n),rows in sorted(groups.items()) for c,r in rows.items()]
    stats=tabulate_experiments(groups,settings)
    write_claims(stats,groups,settings)
    csv_out('all_physical_rates.csv',allrates)
    names={'A':'A_overall','B':'B_neural_correction','C':'C_factorial','D':'D_joint_vs_independent',
           'E':'E_capacity','F':'F_causal_neighborhood','G':'G_probability_model'}
    for letter,suffix in names.items():
        keep=lambda r: r['config'].startswith(letter) and r['sequences']==0
        csv_out(f'ablation_{suffix}.csv',(r for r in allrates if keep(r)))
        csv_out(f'ablation_{letter}_per_case.csv',(r for r in by_case if keep(r)))
    csv_out('ablation_D_sequence_scaling.csv',(r for r in allrates if r['config'] in ('D0','D3')))
    csv_out('ablation_D_shared_support.csv',supports)
    csv_out('ablation_D_cross_sequence.csv',(r for r in residual if r['config'] in ('D0','D3')))
    csv_out('ablation_C_global_vs_volume.csv',(r for r in allrates if r['config'] in ('C01','C20','C-pool','C11')))
    csv_out('ablation_C_side_information.csv',(r for r in ledger if r['config'].startswith('C')))
    sites=defaultdict(list)
    for (tag,n),rows in groups.items():
        if tag.startswith('C') and not n:
            for case,row in rows.items():
                sites[(tag,case.split('-')[1])].append(row)
    csv_out('ablation_C_site_analysis.csv',(dict(config=t,site=s,**rate_group(r)) for (t,s),r in sites.items()))
    wide_record=STUDY/'checkpoints/wide-selected.json'
    wide_logs=STUDY/'logs/wide-training.json'
    if wide_record.exists() and wide_logs.exists():
        wide=read(wide_record)
        training=read(wide_logs)
        selected_step=wide['selected']['step']
        csv_out('ablation_E_equal_parameter_training.csv',
                (dict(step=r['step'],parameters=wide['parameters'],development_file_bytes=r['complete_bytes'],
                      development_cases=len(r['scans']),chosen=r['step']==selected_step) for r in training['validation']))
        write(RESULTS/'ablation_E_training_logs.json',dict(checkpoint=wide,measurements=training))
    csv_out('ablation_B_residual_statistics.csv',(r for r in residual if r['config'] in ('A3','A4','B01','B10')))
    csv_out('ablation_G_context_groups.csv',(r for r in allrates if r['config'].startswith('G-no')))
    csv_out('ablation_G_entropy_breakdown.csv',(r for r in probabilities if r['config'].startswith('G') or r['config']=='C11'))
    csv_out('residual_statistics.csv',residual)
    csv_out('rank_distribution.csv',ranks)
    csv_out('probability_cross_entropy.csv',probabilities)
    csv_out('scale_calibration.csv',scale)
    csv_out('physical_payload_accounting.csv',ledger)
    csv_out('adaptation_coefficients.csv',coefficients)
    csv_out('runtime_breakdown.csv',runtime)
    csv_out('resource_accounting.csv',assets_)
    csv_out('exactness_audit.csv',exact)
    write(RESULTS/'ablation_A_exactness.json',[r for r in exact if r['config'].startswith('A')])

    expected=sum(read(STUDY/'configs/configuration_deduplication.json')['case_config_counts'].values())+72
    measured=sum(len(rs) for (tag,n),rs in groups.items() if tag not in ALIASES)
    write(RESULTS/'study_status.json',dict(case_configurations=measured,planned=expected,verified_volume_records=len(exact),
                                          frozen_main_results_audited=True))
    report=[
        '# MaskLink 整卷消融证据', '',
        f'已有 {measured}/{expected} 个预定病例配置和 {len(exact)} 卷独立解码证据。',
        '物理码率按实际存储体素计算。表格中的病例数对应当前已取得独立解码记录的病例。',
        '', '| 配置 | 序列数约束 | 病例 | 完整码率 | 共享资源计入后 |',
        '|---|---:|---:|---:|---:|',
        *(f"| {r['config']} | {r['sequences'] or '全部'} | {r['cases']} | {r['bpv']:.6f} | {r['level2_bpv']:.6f} |" for r in allrates),
        '', '[完整配对统计](../tables/paired_bootstrap.csv) · [独立无损验收](../tables/exactness_audit.csv) · [资源记录](../tables/resource_accounting.csv)']
    (STUDY/'reports/final_ablation_report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    (STUDY/'reports/statistical_analysis.md').write_text(
        '# 配对统计规则\n\n每个受试者是一次重采样单位。抽样次数为 10,000，种子为 20261202。每次按总字节除以总体素重算体素加权率，95% 区间取 2.5% 与 97.5% 分位。配对差值为前配置减后配置。交互用 R10 + R01 − R00 − R11。区间描述机制子样本的不确定性。\n\n见 [配对统计](../tables/paired_bootstrap.csv)。\n',encoding='utf-8')
    negatives=[r for r in stats if r['weighted_ci_lower']<=0.]
    note=['# 结果方向与不确定性','',
          'IXI 的已冻结单序列补充实验来自一例，T2 和 PD 两卷均比同卷 JPEG XL 大，合计大 4.41%。[逐卷结果](ixi_standalone.md)',
          '', '以下实测比较的 95% 区间贴近零、包含零或落在零以下。',
          '',*(f"- {r['experiment']} {r['comparison']} 为 {r['weighted_delta_bpv']:.6f} bpv，区间 [{r['weighted_ci_lower']:.6f}, {r['weighted_ci_upper']:.6f}]，病例数 {r['cases']}。" for r in negatives)]
    (STUDY/'reports/negative_results.md').write_text('\n'.join(note)+'\n',encoding='utf-8')


if __name__=='__main__':
    body()
