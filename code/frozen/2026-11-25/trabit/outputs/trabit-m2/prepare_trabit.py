"""Validate the Kaggle manifests and cache native integer MRI voxels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def manifest(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        ids = [int(row['scan_id']) for row in csv.DictReader(stream)]
    if len(ids) != len(set(ids)):
        raise ValueError(f'Duplicate scan IDs in {path}')
    return ids


def prepare(data, cache, partition, ids):
    records = {}
    with ZipFile(data / f'{partition}.zip') as archive:
        members = {name for name in archive.namelist() if name.endswith('.nii')}
        expected = {f'mri_{scan_id:08d}.nii' for scan_id in ids}
        if members != expected or len(ids) != {'train': 70, 'test': 30}[partition]:
            raise ValueError(f'{partition} NIfTI files do not match the Kaggle manifest')
        for scan_id in sorted(ids):
            name = f'mri_{scan_id:08d}.nii'
            raw = archive.read(name)
            img = nib.Nifti1Image.from_bytes(raw)
            native = np.asarray(img.dataobj.get_unscaled())
            if (native.ndim != 4 or native.shape[-1] != 1 or native.dtype.kind != 'i'
                    or native.dtype.itemsize != 2):
                raise ValueError(f'{name} is not a single-volume int16 MRI: {native.shape}, {native.dtype}')
            voxels = np.ascontiguousarray(native[..., 0].transpose(2, 1, 0), dtype=np.int16)
            target = cache / f'{scan_id:08d}.npy'
            with target.with_suffix('.tmp').open('wb') as stream:
                np.save(stream, voxels, allow_pickle=False)
            target.with_suffix('.tmp').replace(target)
            records[str(scan_id)] = dict(
                shape_xyz=list(native.shape[:3]), source_name=name,
                min=int(voxels.min()), max=int(voxels.max()), nonzero=int(np.count_nonzero(voxels)),
                dtype=native.dtype.str, slope=float(img.dataobj.slope), intercept=float(img.dataobj.inter),
                nifti_sha256=hashlib.sha256(raw).hexdigest(),
                voxels_zyx_sha256=hashlib.sha256(voxels).hexdigest(),
            )
    print(f'{partition}: cached {len(records)} native int16 volumes', flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--partition', choices=('train', 'test'), required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    train = manifest(args.data / 'train.csv')
    test = manifest(args.data / 'test_sample_submission.csv')
    if set(train) & set(test):
        raise ValueError('Kaggle train and test scan IDs overlap')
    ranked = sorted(train, key=lambda case: hashlib.sha256(f'trabit-m2-v1:{case}'.encode()).digest())
    split = dict(train=sorted(ranked[10:]), validation=sorted(ranked[:10]), test=sorted(test))
    save_json(args.cache / 'split.json', split)
    records = prepare(args.data, args.cache, args.partition, train if args.partition == 'train' else test)
    save_json(args.cache / f'{args.partition}-data.json', records)


if __name__ == '__main__':
    main()
