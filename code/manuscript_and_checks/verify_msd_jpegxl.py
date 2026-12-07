"""Evaluate the existing lossless JPEG XL wrapper on the frozen MSD test arrays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from struct import Struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'msd_deps'))
import imagecodecs
import nibabel
import numpy as np

HEADER = Struct('<8sI')
LENGTH = Struct('<I')
MAGIC = b'JXL16LS1'
MODES = ('flair', 't1', 't1ce', 't2')


def evaluate_case(task):
    case, source, rows, output = task
    if output.exists():
        cached = json.loads(output.read_text(encoding='utf-8'))
        if len(cached) == 4 and all(row['exact'] and row['source_sha256'] == rows[row['modality']]['source_sha256'] for row in cached):
            return cached
    image = nibabel.load(source / f'{case}.nii.gz')
    if image.shape != (240, 240, 155, 4) or image.dataobj.slope != 1 or image.dataobj.inter != 0:
        raise ValueError(f'Unexpected grid or scaling for {case}')
    raw = np.asanyarray(image.dataobj.get_unscaled())
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 65535 or not np.array_equal(raw, np.rint(raw)):
        raise ValueError(f'Noncanonical uint16 values for {case}')
    result = []
    for index, mode in enumerate(MODES):
        target = np.ascontiguousarray(raw[..., index].T, dtype='<u2')
        expected = rows[mode]
        source_hash = sha256(target).hexdigest()
        if source_hash != expected['source_sha256'] or target.size != int(expected['voxels']):
            raise ValueError(f'Frozen source mismatch: {case}/{mode}')
        shifted = target ^ np.uint16(32768)
        frames = [imagecodecs.jpegxl_encode(plane, lossless=True, bitspersample=16, numthreads=1) for plane in shifted]
        stream = b''.join((HEADER.pack(MAGIC, len(frames)), *(LENGTH.pack(len(frame)) for frame in frames), *frames))
        magic, count = HEADER.unpack_from(stream)
        offset = HEADER.size + count * LENGTH.size
        decoded_hash = sha256()
        for (size,) in LENGTH.iter_unpack(stream[HEADER.size:offset]):
            decoded = imagecodecs.jpegxl_decode(stream[offset:offset + size], numthreads=1)
            if decoded.dtype != np.uint16 or decoded.shape != target.shape[1:]:
                raise ValueError(f'Invalid decoded frame for {case}/{mode}')
            decoded_hash.update(decoded ^ np.uint16(32768))
            offset += size
        if magic != MAGIC or count != target.shape[0] or decoded_hash.hexdigest() != source_hash or offset != len(stream):
            raise ValueError(f'JPEG XL round trip failed for {case}/{mode}')
        result.append({'case':case,'modality':mode,'voxels':target.size,'source_sha256':source_hash,
                       'stream_sha256':sha256(stream).hexdigest(),'bytes':len(stream),'scale_bytes':int(expected['bytes']), 'exact':True})
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result), encoding='utf-8')
    tmp.replace(output)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--scale-ledger', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if imagecodecs.jpegxl_version() != 'libjxl 0.11.1':
        raise RuntimeError(imagecodecs.jpegxl_version())
    with args.scale_ledger.open(encoding='utf-8', newline='') as file:
        frozen = {}
        for row in csv.DictReader(file):
            assert row['exact'] == 'True'
            frozen.setdefault(row['case'], {})[row['modality']] = row
    assert len(frozen) == 266 and all(set(rows) == set(MODES) for rows in frozen.values())
    out = HERE / 'msd_jpegxl'
    out.mkdir(exist_ok=True)
    tasks = [(case, args.source, rows, out / f'{case}.json') for case, rows in frozen.items()]
    full = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(evaluate_case, tasks), start=1):
            full.extend(result)
            if i % 20 == 0 or i == 1 or i == 266:
                print(f'{i}/266 cases verified', flush=True)
    assert len(full) == 1064 and sum(row['voxels'] for row in full) == 9499392000
    def totals(rows):
        byte_count = sum(row['bytes'] for row in rows)
        voxels = sum(row['voxels'] for row in rows)
        scale = sum(row['scale_bytes'] for row in rows)
        return {'bytes':byte_count,'voxels':voxels,'bpv':8*byte_count/voxels,'scale_saving_percent':100*(1-scale/byte_count),
                'scale_wins':sum(row['scale_bytes'] < row['bytes'] for row in rows),'verified_volumes':len(rows)}
    summary = {**totals(full),'libjxl':'0.11.1','cases':266,'per_sequence':{mode:totals([r for r in full if r['modality']==mode]) for mode in MODES}}
    (out / 'summary.json').write_text(json.dumps(summary,indent=2), encoding='utf-8')
    with (out / 'volumes.csv').open('w',encoding='utf-8',newline='') as file:
        writer = csv.DictWriter(file,full[0]);writer.writeheader();writer.writerows(full)
    print(json.dumps(summary,indent=2),flush=True)
