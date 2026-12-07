"""Matched whole-volume ablations of the frozen MaskLink A6 release."""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
import csv
import io
from pathlib import Path
from time import perf_counter

from codec_a6 import HERE, ROOT, RELEASE, atomic_data, digest, impl, initialize, presets, read, write
from evaluate_pilot import load, proof_path, volume_id
from probability import MATCHED_DLL

OUT = HERE / 'ablation'
WORK = ROOT / 'work/masklink-a6/ablation'
ARMS = {
    'full': {},
    'no-intensity': {'intensity': False},
    'no-scale': {'scale': False},
    'no-neural': {'intensity': False, 'scale': False},
    'no-fit': {'adapt': 'off'},
    'in-plane': {'history': 0},
    'frozen-probability': {'probability': 'freeze-neutral'},
}
LABELS = {
    'full': '完整 A6',
    'no-intensity': '关闭强度头',
    'no-scale': '关闭尺度头',
    'no-neural': '关闭双头（A5）',
    'no-fit': '关闭逐卷拟合',
    'in-plane': '细层仅用平面内上下文',
    'frozen-probability': '冻结算术概率',
}


def ablation_preset(dataset, arm):
    model = deepcopy(presets()[dataset])
    model['config'].update(ARMS[arm])
    if arm == 'no-neural':
        del model['assets']['calibrator']
        model['parameters'] = 0
    return model


def lock():
    presets()
    release = read(RELEASE)
    panel = read(HERE / 'pilot-manifest.json')
    if panel['release_sha256'] != digest(RELEASE):
        raise ValueError('Pilot and A6 release hashes differ')
    expected_dll = read(impl.STUDY / 'reproducibility/probability_frozen_prior_build.json')['dll']
    if digest(MATCHED_DLL) != expected_dll:
        raise ValueError('Frozen-prior arithmetic library differs')
    baseline = {}
    for job in panel['volumes']:
        path = proof_path(job)
        proof = read(path)
        if (proof['job'] != job or not proof['exact'] or proof['release_sha256'] != panel['release_sha256']
                or any(proof[k] != proof['decode'][k] for k in ('dtype', 'shape', 'stream_sha256'))
                or proof['decode']['sha256'] != job['sha256']
                or digest(Path(proof['path'])) != proof['stream_sha256']
                or Path(proof['path']).stat().st_size != proof['bytes']):
            raise ValueError(f'Missing matching production proof for {volume_id(job)}')
        baseline['/'.join(map(str, volume_id(job)))] = dict(bytes=proof['bytes'], dtype=proof['dtype'],
                                                          sha256=proof['stream_sha256'])
    if len(baseline) != 21:
        raise ValueError('Unexpected A6 ablation panel size')
    protocol = dict(**panel, arms=ARMS, baseline=baseline, sources={
        'script': digest(Path(__file__)),
        'probability.py': digest(impl.STUDY / 'scripts/probability.py'),
        'frozen_probability_dll': expected_dll,
    }, shared_resources={
        ds: {arm: dict(parameters=model['parameters'],
                       weights=sum(asset['bytes'] for key, asset in model['assets'].items() if key == 'calibrator'),
                       template=sum(asset['bytes'] for key, asset in model['assets'].items() if key == 'template'),
                       libraries=release['libraries']['stencil.dll']['bytes']
                       + (MATCHED_DLL.stat().st_size if arm == 'frozen-probability'
                          else release['libraries']['range.dll']['bytes']))
             for arm in ARMS for model in (ablation_preset(ds, arm),)}
        for ds in panel['cases']})
    write(OUT / 'protocol.json', protocol, immutable=True)
    return protocol


def stream_path(job, arm):
    dataset, case, mode = volume_id(job)
    return WORK / arm / dataset / str(case) / f'{mode}.stream'


def encode_group(job, arms):
    dataset, case, mode = volume_id(job)
    source = load(job)
    if impl.sha_bytes(source) != job['sha256'] or source.size != job['voxels']:
        raise ValueError(f'Source differs from frozen A6 for {volume_id(job)}')
    mask = impl.domain.proxy(source) != 0 if dataset != 'trabit' else None
    first = arms[0]
    model = ablation_preset(dataset, first)
    started = perf_counter()
    net = impl.Predictor(model['config'], mode, 'cuda', {}, mask, preset=model)
    prepared = impl.extract(source, net)
    feature_seconds = perf_counter() - started
    results = []
    for arm in arms:
        if arm != first:
            net.cfg = ablation_preset(dataset, arm)['config']
        started = perf_counter()
        data, ledger, _, _ = impl.encode(source, net, mode, prepared=prepared)
        impl.torch.cuda.synchronize()
        path = stream_path(job, arm)
        atomic_data(path, data)
        record = dict(bytes=len(data), stream_sha256=impl.sha_bytes(data), ledger=ledger,
                      shape=list(source.shape), dtype=source.dtype.str,
                      encode_seconds=feature_seconds + (perf_counter() - started),
                      feature_cache_used=arm != first)
        results.append((arm, record))
        print('encoded', arm, dataset, case, mode, len(data), flush=True)
    return results


def decode_one(job, arm, encoded, protocol_sha):
    dataset, _, mode = volume_id(job)
    path = stream_path(job, arm)
    data = path.read_bytes()
    if len(data) != encoded['bytes'] or impl.sha_bytes(data) != encoded['stream_sha256']:
        raise ValueError(f'Changed ablation bitstream: {path}')
    model = ablation_preset(dataset, arm)
    started = perf_counter()
    restored, _ = impl.decode(data, 'cuda', {}, presets={dataset: model}, expected_stream=(dataset, mode))
    impl.torch.cuda.synchronize()
    elapsed = perf_counter() - started
    if (impl.sha_bytes(restored) != job['sha256'] or restored.dtype.str != encoded['dtype']
            or list(restored.shape) != encoded['shape']):
        raise ValueError(f'Independent lossless decode failed: {path}')
    result = dict(job=job, arm=arm, protocol_sha256=protocol_sha, exact=True,
                  decode_seconds=elapsed, **encoded)
    write(path.with_suffix('.json'), result)
    print('verified', arm, *volume_id(job), encoded['bytes'], flush=True)


def baseline_row(job):
    proof = read(proof_path(job))
    return dict(job=job, arm='full', bytes=proof['bytes'], stream_sha256=proof['stream_sha256'],
                ledger=proof['ledger'], shape=proof['shape'], dtype=proof['dtype'], exact=True,
                encode_seconds=proof['encode_seconds'], decode_seconds=proof['decode']['decode_seconds'],
                feature_cache_used=False)


def ablation_row(job, arm, protocol_sha, audit=False):
    path = stream_path(job, arm)
    proof = read(path.with_suffix('.json'))
    if (proof['job'] != job or proof['arm'] != arm or not proof['exact']
            or proof['protocol_sha256'] != protocol_sha or path.stat().st_size != proof['bytes']
            or (audit and digest(path) != proof['stream_sha256'])):
        raise ValueError(f'Invalid lossless proof: {path}')
    return proof


def run(protocol, protocol_sha, workers, decode_workers):
    def groups():
        for family in (('no-intensity',), ('no-scale',), ('no-neural',),
                       ('no-fit', 'frozen-probability'), ('in-plane',)):
            for job in protocol['volumes']:
                arms = tuple(arm for arm in family if not stream_path(job, arm).with_suffix('.json').exists())
                if arms:
                    yield job, arms
    todo = iter(groups())
    pending = {}
    with (ProcessPoolExecutor(workers, initializer=initialize) as enc,
          ProcessPoolExecutor(decode_workers, initializer=initialize) as dec):
        def submit():
            group = next(todo, None)
            if group:
                job, arms = group
                pending[enc.submit(encode_group, job, arms)] = (job, None)
        for _ in range(workers + decode_workers):
            submit()
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                job, peers = pending.pop(future)
                records = future.result()
                if peers is None:
                    peers = [len(records)]
                    for arm, record in records:
                        pending[dec.submit(decode_one, job, arm, record, protocol_sha)] = (job, peers)
                else:
                    peers[0] -= 1
                    if not peers[0]:
                        submit()


def write_report(protocol, overview, effects):
    text = ['# 冻结版 MaskLink A6 整卷消融', '',
            '沿用先导评测的 9 例共 21 卷。TRABIT 3 例 T1，BraTS 3 例四序列，其中 1 例为 float32，'
            'IXI 3 个站点各 1 例 T2/PD。完整 A6 引用同卷冻结码流。各变体用独立进程解码，'
            '逐卷核对原始体素哈希、形状和类型。参数在生成消融码流前定义。', '',
            '关闭强度头后移除强度预测列并重新拟合。关闭尺度头后使用原有统计尺度。关闭逐卷拟合后，'
            '强度头的校正项系数为零，原有神经尺度头和舍入包仍按变体实际码流计费。平面内配置'
            '同时屏蔽细层预测、尺度上下文及阶段分组中的跨层输入。冻结概率配置沿用原算术符号、'
            '中性初始先验及上下文计算，冻结在线计数。所有方法保留相同的整卷封装和粗层机制。', '',
            '| 配置 | TRABIT bpv | BraTS bpv | IXI bpv |',
            '|---|---:|---:|---:|']
    for arm, label in LABELS.items():
        text.append('| ' + label + ' | ' + ' | '.join(f"{group[arm]['bpv']:.6f}" for group in overview.values()) + ' |')
    text.extend(['', '以上均按存储体素计。下表将权重、模板及变体使用的专用 DLL 在每个数据集子组内各计一次。', '',
                 '| 配置 | TRABIT 归档 bpv | BraTS 归档 bpv | IXI 归档 bpv |',
                 '|---|---:|---:|---:|'])
    for arm, label in LABELS.items():
        text.append('| ' + label + ' | ' + ' | '.join(f"{group[arm]['archive_bpv']:.6f}" for group in overview.values()) + ' |')
    text.extend(['', '双头交互以单头收益之和为参照，正值表示两头合用时多省的码率。', '',
                 '| 数据集 | 双头交互（bpv） | 各病例交互范围（bpv） |',
                 '|---|---:|---:|'])
    for ds, effect in effects.items():
        vals = list(effect['per_case_bpv'].values())
        text.append(f"| {ds} | {effect['bpv']:+.6f} | {min(vals):+.6f} 至 {max(vals):+.6f} |")
    text.extend(['', '每个数据集各 3 例，汇总描述固定面板上的机制效应。编解码计时随并发负载变化，'
                 '基准计时取自先导评测。逐卷 JSON 汇总包含各物理字段字节数和计时。', '',
                 '[协议](protocol.json) · [逐卷 CSV](volumes.csv) · [汇总 JSON](summary.json)', ''])
    atomic_data(OUT / 'report.md', '\n'.join(text).encode('utf-8'))


def summarize(protocol, protocol_sha):
    rows = []
    overview, effects = {}, {}
    for dataset, cases in protocol['cases'].items():
        jobs = [job for job in protocol['volumes'] if job['dataset'] == dataset]
        groups = {arm: [baseline_row(job) if arm == 'full' else ablation_row(job, arm, protocol_sha, audit=True)
                        for job in jobs] for arm in ARMS}
        voxels = sum(job['voxels'] for job in jobs)
        full = sum(r['bytes'] for r in groups['full'])
        scores = {}
        for arm, group in groups.items():
            rows.extend(group)
            resources = protocol['shared_resources'][dataset][arm]
            shared = sum(resources[key] for key in ('weights', 'template', 'libraries'))
            size = sum(r['bytes'] for r in group)
            scores[arm] = dict(bytes=size, bpv=8*size/voxels, exact=len(group),
                               delta_bpv=8*(size-full)/voxels,
                               archive_bytes=size+shared, archive_bpv=8*(size+shared)/voxels,
                               shared_bytes=shared, **resources)
        overview[dataset] = scores
        signs = {'no-intensity': 1, 'no-scale': 1, 'no-neural': -1, 'full': -1}
        by_case = defaultdict(int)
        n_case = defaultdict(int)
        for arm, sign in signs.items():
            for r in groups[arm]:
                by_case[r['job']['case']] += sign*r['bytes']
        for job in jobs:
            n_case[job['case']] += job['voxels']
        effects[dataset] = dict(bpv=8*sum(by_case.values())/voxels,
                                per_case_bpv={str(case): 8*by_case[case]/n_case[case] for case in cases})
    flat = [dict(**row['job'], **{k: row[k] for k in ('arm', 'bytes', 'stream_sha256', 'dtype', 'exact',
                                                    'encode_seconds', 'decode_seconds', 'feature_cache_used')})
            for row in rows]
    if len(flat) != len(ARMS)*len(protocol['volumes']):
        raise ValueError('Incomplete matched matrix')
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(flat[0]))
    writer.writeheader()
    writer.writerows(flat)
    atomic_data(OUT / 'volumes.csv', output.getvalue().encode('utf-8'))
    write(OUT / 'summary.json', dict(exact=len(rows), overview=overview, interaction=effects, volumes=rows))
    write_report(protocol, overview, effects)
    print('complete', len(rows), 'lossless results', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--decode-workers', type=int, default=2)
    options = parser.parse_args()
    protocol = lock()
    protocol_sha = digest(OUT / 'protocol.json')
    print('locked', len(protocol['volumes']), 'whole volumes and', len(ARMS), 'configurations', flush=True)
    run(protocol, protocol_sha, options.workers, options.decode_workers)
    summarize(protocol, protocol_sha)
