"""Assemble complete-volume comparison on the three frozen A6 test splits."""
import csv
import io
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

from codec_a6 import HERE, ROOT, atomic_data, digest, impl, read, write
from evaluate_pilot import load

HISTORY = ROOT.parent / 'ni-s/outputs/tmi-final'
IXI = HISTORY / 'experiment_results/ixi-full-cohort'
HISTORY_WORK = HISTORY.parents[1] / 'work'
OUT = HERE / 'comparisons'
WORK = ROOT / 'work/masklink-a6/comparisons'
sys.path.insert(0, str(IXI / 'scripts'))
from conventional import HEADER, LENGTH, METHODS, code_stream, decode_stream


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def key(dataset, case, mode):
    return dataset, str(case), mode


def historical_slots(baseline):
    records = {}
    for row in csv_rows(IXI / 'baseline_per_modality.csv'):
        method = row['method']
        if row['partition'] != 'test':
            continue
        slot = key('ixi', row['case'], row['modality'])
        old = baseline[slot]
        path = Path(row['stream'])
        if (row['exact'] != 'True' or int(row['mismatch_count']) != 0
                or row['source_sha256'] != old['sha256'] or row['reconstruction_sha256'] != old['sha256']
                or row['dtype'] != old['dtype'] or row['voxels'] != old['voxels']
                or path.stat().st_size != int(row['bytes']) or digest(path) != row['stream_sha256']):
            raise ValueError(f'IXI baseline proof differs for {slot}/{method}')
        if method == 'JPEGXL':
            if row['bytes'] != old['jpegxl_bytes']:
                raise ValueError(f'JPEG XL aggregate mismatch for {slot}')
            continue
        records[slot, method] = dict(bytes=int(row['bytes']), sha256=row['stream_sha256'],
                                     source='reused_ixi_stream', path=str(path))

    cases = read(HISTORY / 'experiment_results/e7/all_results.json')['cases']
    for case in cases:
        dataset = case['dataset']
        if dataset == 'IXI':
            continue
        modes = ('T1',) if dataset == 'TRABIT2019' else ('t1', 't2', 'flair')
        ds = 'trabit' if dataset == 'TRABIT2019' else 'brats'
        for index, (mode, stream) in enumerate(zip(modes, case['methods']['JPEG2000']['streams'], strict=True)):
            slot = key(ds, case['subject_id'], mode)
            old = baseline[slot]
            path = HISTORY_WORK / 'e7-codec' / dataset / case['subject_id'] / f'JPEG2000.{index}'
            if (stream['mismatch_count'] != 0 or stream['reconstruction_hash'] != old['sha256']
                    or case['voxel_count'] != int(old['voxels'])
                    or path.stat().st_size != stream['bytes'] or digest(path) != stream['sha256']):
                raise ValueError(f'JPEG 2000 baseline proof differs for {slot}')
            records[slot, 'JPEG2000'] = dict(bytes=stream['bytes'], sha256=stream['sha256'],
                                             source='reused_e7_stream', path=str(path))

    cases = read(HISTORY / 'experiment_results/e4/holdout_results.json')['cases']
    framed = {}
    for case in cases:
        record = case['jpeg_ls']
        subject = case['subject_id']
        path = HISTORY_WORK / 'e4-runs' / subject / 'jpeg-ls.frames'
        payload = path.read_bytes()
        if not record['exact_match'] or impl.sha_bytes(payload) != record['sha256']:
            raise ValueError(f'JPEG-LS packet record differs for {subject}')
        offset = 0
        for mode, lengths in zip(('t1', 't2', 'flair'), case['frame_lengths'], strict=True):
            slot = key('brats', subject, mode)
            proof = record['verification'][mode]
            size = sum(lengths)
            if (record['modality_bytes'][mode] != size or proof['mismatch_count'] != 0
                    or proof['reconstruction_hash'] != baseline[slot]['sha256']):
                raise ValueError(f'JPEG-LS phase evidence differs for {slot}')
            header = HEADER.pack(METHODS['JPEG-LS'][0], len(lengths))
            framed[slot] = header + b''.join(LENGTH.pack(n) for n in lengths) + payload[offset:offset + size]
            offset += size
        if offset != len(payload):
            raise ValueError(f'Unaccounted JPEG-LS packets for {subject}')
    return records, framed


def materialize(slot, row, methods, framed, old_length):
    ds, case, mode = slot
    result = {}
    required = []
    for method in methods:
        path = WORK / ds / case / f'{mode}.{method}.stream'
        proof = path.with_suffix('.json')
        if proof.exists():
            cached = read(proof)
            if (cached['voxel_sha256'] != row['sha256'] or cached['dtype'] != row['dtype']
                    or not cached['exact'] or digest(path) != cached['sha256']
                    or path.stat().st_size != cached['bytes']):
                raise ValueError(f'Cached comparator differs for {slot}/{method}')
            result[slot, method] = cached
        else:
            required.append((method, path))
    if not required:
        return result
    source = load(dict(dataset=ds, case=int(case) if ds == 'trabit' else case, modality=mode))
    if impl.sha_bytes(source) != row['sha256'] or source.dtype.str != row['dtype']:
        raise ValueError(f'Frozen source differs for {slot}')
    proxy = impl.domain.proxy(source)
    for method, path in required:
        if method == 'JPEG-LS' and framed is not None:
            stream = framed
            origin = 'reframed_e4_packets'
        else:
            stream, header_bytes = code_stream(proxy, method)
            origin = 'new_roundtrip'
            if ds == 'trabit' and method == 'JPEG-LS':
                if len(stream) - header_bytes != old_length:
                    raise ValueError(f'CharLS payload size differs from the historical result for {slot}')
                origin = 'reproduced_historical_charls'
        extra = b''
        if source.dtype.str == '<f4':
            extra = impl.domain_codec.float_extra(source, proxy)
            stream = b'MLCVF321' + impl.PACK(extra) + stream
        atomic_data(path, stream)
        physical = path.read_bytes()
        if physical.startswith(b'MLCVF321'):
            reader = impl.Reader(physical[8:])
            extra = bytes(reader.packet())
            restored = impl.domain_codec.restore(decode_stream(physical[8 + reader.at:], method),
                                                '<f4', extra)
        else:
            restored = decode_stream(physical, method)
        if restored.dtype != source.dtype or restored.shape != source.shape or impl.sha_bytes(restored) != row['sha256']:
            raise ValueError(f'Lossless verification failed for {slot}/{method}')
        evidence = dict(bytes=len(physical), sha256=impl.sha_bytes(physical), voxel_sha256=row['sha256'],
                        dtype=row['dtype'], exact=True, source=origin, path=str(path))
        write(path.with_suffix('.json'), evidence)
        result[slot, method] = evidence
    return result


def main():
    rows = csv_rows(HERE / 'full-volumes.csv') + csv_rows(HERE / 'ixi-full-volumes.csv')
    baseline = {key(r['dataset'], r['case'], r['modality']): r for r in rows}
    if len(baseline) != len(rows) or any(r['exact'] != 'True' for r in rows):
        raise ValueError('A6 comparison input lacks a unique exact proof')
    if Counter(r['dataset'] for r in rows) != {'trabit': 30, 'brats': 500, 'ixi': 234}:
        raise ValueError('A6 comparison coverage differs')
    records, framed = historical_slots(baseline)
    old_lengths = {str(c['scan_id']): c['jpeg_ls']['bytes']
                   for c in read(HERE.parent / 'trabit-m2/test-results.json')['cases']}
    print(f'Reused {len(records)} verified files, found {len(framed)} historical JPEG-LS packet sets', flush=True)
    methods = ('JPEG-LS', 'JPEG2000')
    pending = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for slot, row in baseline.items():
            missing = [method for method in methods if (slot, method) not in records]
            if missing:
                pending.append(pool.submit(materialize, slot, row, missing, framed.get(slot),
                                           old_lengths.get(slot[1])))
        for index, future in enumerate(as_completed(pending), 1):
            records.update(future.result())
            if index % 50 == 0 or index == len(pending):
                print(f'Checked {index}/{len(pending)} volumes needing new envelopes or coding', flush=True)
    ixi_pairs = set(read(HERE / 'ixi-full-manifest.json')['paired_cases'])
    bcm = read(HERE / 'matched-baseline-inventory.json')['per_volume']
    for row in bcm:
        slot = key('trabit', row['scan_id'], 'T1')
        if row['source_sha256'] != baseline[slot]['sha256']:
            raise ValueError(f'BCM-Net evidence does not match {slot}')
        records[slot, 'BCM-Net'] = dict(bytes=row['bcm_net_bytes'], source='reused_bcm_net')
    result = []
    for slot, row in baseline.items():
        item = dict(dataset=row['dataset'], case=row['case'], modality=row['modality'],
                    voxels=int(row['voxels']), dtype=row['dtype'], source_sha256=row['sha256'],
                    A6=int(row['bytes']), JPEGXL=int(row['jpegxl_bytes']))
        for method in (*methods, 'BCM-Net'):
            evidence = records.get((slot, method))
            item[method] = evidence['bytes'] if evidence else None
            item[method + '_source'] = evidence['source'] if evidence else None
        result.append(item)

    panels = {ds: [r for r in result if r['dataset'] == ds] for ds in ('trabit', 'brats', 'ixi')}
    panels['ixi_paired'] = [r for r in panels['ixi'] if r['case'] in ixi_pairs]
    panels['ixi_standalone'] = [r for r in panels['ixi'] if r['case'] not in ixi_pairs]
    scores = {}
    for label, panel in panels.items():
        voxels = sum(r['voxels'] for r in panel)
        rates = {}
        for method in ('A6', 'JPEGXL', *methods, 'BCM-Net'):
            sizes = [r[method] for r in panel if r[method] is not None]
            if len(sizes) == len(panel):
                size = sum(sizes)
                rates[method] = dict(bytes=size, bpv=8*size/voxels,
                                     provenance=dict(Counter(r[method + '_source'] for r in panel))
                                     if method in (*methods, 'BCM-Net') else {'frozen': len(panel)})
            elif method != 'BCM-Net' or sizes:
                raise ValueError(f'Incomplete comparison for {label}/{method}')
        scores[label] = dict(volumes=len(panel), subjects=len({r['case'] for r in panel}), voxels=voxels, rates=rates)
    data = io.StringIO(newline='')
    writer = csv.DictWriter(data, fieldnames=list(result[0]))
    writer.writeheader()
    writer.writerows(result)
    atomic_data(OUT / 'volumes.csv', data.getvalue().encode('utf-8'))
    write(OUT / 'summary.json', dict(metric='Physical bitstream bits per stored voxel',
                                    float32='Integer proxy plus transmitted bit-exact XOR side data',
                                    cohorts=scores))
    print(f'Complete: {len(result)} matched volumes', flush=True)


if __name__ == '__main__':
    main()
