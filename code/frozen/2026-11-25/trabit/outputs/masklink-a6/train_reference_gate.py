"""Train the reference correction on the original training partitions."""
import argparse
import io
from pathlib import Path
import tarfile
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from codec_a6 import digest, impl, initialize, read, write
from evaluate_msd_test266 import DATA, SHAPE
from fetch_msd_test266 import CHUNK
from reference_gate import MODES, MSD, RESULT, ReferenceGate, profile

SEED = 42
STEPS = 1600
TRAIN_CASES = 16
PATCH = 40
BATCH = 12


def msd_training_cases():
    official = read(DATA / 'dataset.json')
    train = {Path(x['image']).name for x in official['training']}
    test = {Path(x).name for x in official['test']}
    if train & test:
        raise ValueError('MSD training and test subjects overlap')
    directory = DATA / 'imagesTr-gate-pilot'
    directory.mkdir(exist_ok=True)
    stream = io.BytesIO()
    for offset in range(0, 6 * CHUNK, CHUNK):
        stream.write((DATA / 'ranges' / f'train-{offset}.bytes').read_bytes())
    stream.seek(0)
    with tarfile.open(fileobj=stream) as archive:
        found = []
        for member in archive:
            path = Path(member.name)
            if path.parent.name != 'imagesTr' or not member.isfile():
                continue
            if path.name not in train or path.name in found:
                raise ValueError(f'Unexpected MSD training member {path.name}')
            raw = archive.extractfile(member).read()
            if len(raw) != member.size:
                raise ValueError(f'Incomplete MSD member {path.name}')
            target = directory / path.name
            if not target.exists() or target.read_bytes() != raw:
                temporary = target.with_suffix('.part')
                temporary.write_bytes(raw)
                temporary.replace(target)
            found.append(path.name)
            if len(found) == TRAIN_CASES:
                return [directory / name for name in found]
    raise ValueError('MSD training archive prefix lacks the requested subjects')


def training_bank(dataset, rng):
    if dataset == MSD:
        files = msd_training_cases()
        cases = [p.name.removesuffix('.nii.gz') for p in files]
        volumes = []
        for path in files:
            img = nib.load(path)
            a = img.dataobj.get_unscaled()
            if (a.shape != SHAPE or img.dataobj.slope != 1. or img.dataobj.inter != 0.
                    or not np.isfinite(a).all() or a.min() < 0 or a.max() > 65535
                    or not np.array_equal(a, np.rint(a))):
                raise ValueError(f'Unexpected MSD training samples in {path.name}')
            volumes.append(np.ascontiguousarray(a.T, dtype='<u2').view('<i2'))
    else:
        split = impl.domain.partitions()[dataset]
        cases = list(rng.choice(split['train'], TRAIN_CASES, replace=False))
        volumes = [np.stack([impl.domain.proxy(impl.domain.load_volume(dataset, case, mode))
                             for mode in MODES[dataset]]) for case in cases]
    return cases, volumes


def sample(volumes, ranks, rng, level, stage, slot):
    step = 1 << level
    patches, references, selections = [], [], []
    while len(patches) < BATCH:
        index = int(rng.integers(len(volumes)))
        volume = volumes[index][:, :, ::step, ::step]
        _, depth, height, width = volume.shape
        z = int(rng.integers(depth))
        ph, pw = min(height, PATCH), min(width, PATCH)
        y = int(rng.integers((height - ph) // 2 + 1)) * 2
        x = int(rng.integers((width - pw) // 2 + 1)) * 2
        center = volume[:, z, y:y+ph, x:x+pw]
        foreground = np.any(center != 0, axis=0)
        if foreground.mean() < .1:
            continue
        rows, cols = np.indices((ph, pw)) % 2
        coarse = (rows == 0) & (cols == 0)
        known = rows == cols if stage else coarse
        positions = rows != cols if stage else (rows == 1) & (cols == 1)
        select = foreground & positions
        select[:5] = select[-5:] = select[:, :5] = select[:, -5:] = False
        if not select.any():
            continue
        planes = np.zeros((5, ph, pw), dtype='<i2')
        for dz in range(-2, 3):
            k = z + dz
            if 0 <= k < depth:
                done = ranks[index][k] < ranks[index][z]
                available = known | positions if done else known
                planes[dz+2] = volume[slot, k, y:y+ph, x:x+pw] * available
        refs = np.zeros_like(center)
        refs[:slot] = center[:slot]
        patches.append((planes, center[slot]))
        references.append(refs)
        selections.append(select)
    planes, target = zip(*patches, strict=True)
    return tuple(torch.as_tensor(np.stack(a), device='cuda') for a in
                 (planes, target, references, selections))


def train(dataset):
    path = RESULT / f'{dataset}-gate.pt'
    if path.exists() and path.with_suffix('.json').exists():
        profile(dataset, gated=True)
        return
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(SEED)
    preset = profile(dataset)
    settings = preset['settings']
    cases, volumes = training_bank(dataset, rng)
    ranks = [np.argsort(impl.vc.slice_order(v.shape[1], settings['spacing'])) for v in volumes]
    print('training subjects', dataset, cases, flush=True)
    base = impl.domain_codec.Calibrator()
    asset = preset['assets']['calibrator']
    base.load_state_dict(torch.load(asset['path'], map_location='cpu', weights_only=True))
    base = base.eval().to('cuda', memory_format=torch.channels_last)
    gate = ReferenceGate(len(MODES[dataset])).cuda()
    optim = torch.optim.AdamW(gate.parameters(), lr=.001, weight_decay=.0001)
    quant, bins = settings['quant_step'], settings['scale_bins']
    start = perf_counter()
    loss_log, metrics = [], []
    for update in range(1, STEPS + 1):
        level = int(rng.choice(4, p=[.73, .20, .055, .015]))
        stage = int(rng.random() < .65)
        slot = int(rng.integers(1, len(MODES[dataset])))
        planes, target, refs, select = sample(volumes, ranks, rng, level, stage, slot)
        planes = planes.float().contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            baseline, base_scale = base(planes, level, stage)
        mean, scale = gate(planes[:, 2], baseline, base_scale, refs, level, stage, slot)
        qmean = mean + (torch.floor(mean / quant + .5) * quant - mean).detach()
        qscale = scale + ((torch.floor(5. + scale * bins + .5).clamp(0, 10) - 5.) / bins - scale).detach()
        error = (qmean - target).abs() / 64.
        loss = ((qscale + error * torch.exp(-qscale) + .075 * error) * select).sum() / select.sum()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 3.)
        optim.step()
        metrics.append(loss.detach())
        if update % 200 == 0:
            average = float(torch.stack(metrics).mean())
            if not np.isfinite(average):
                raise ValueError(f'Nonfinite training loss for {dataset}')
            row = dict(step=update, loss=average, seconds=perf_counter()-start)
            loss_log.append(row)
            print('training', dataset, row, flush=True)
            metrics.clear()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.part')
    torch.save({k: v.detach().cpu().half() for k, v in gate.state_dict().items()}, temp)
    temp.replace(path)
    write(path.with_suffix('.json'), dict(sha256=digest(path), bytes=path.stat().st_size,
          parameters=sum(x.numel() for x in gate.parameters()), dataset=dataset,
          modalities=list(MODES[dataset]), calibrator_sha256=asset['sha256'], train_cases=cases,
          seed=SEED, steps=STEPS, training_script_sha256=digest(Path(__file__)), loss_log=loss_log))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=list(MODES))
    args = parser.parse_args()
    initialize()
    for dataset in args.datasets:
        train(dataset)
