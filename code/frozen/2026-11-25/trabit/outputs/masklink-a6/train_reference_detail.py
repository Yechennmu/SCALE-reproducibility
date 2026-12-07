"""Fit the detail gate on fixed training subjects and causal target patches."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from codec_a6 import digest, impl, initialize, read, write
from reference_detail import QUANT, RESULT, DetailGate, profile
from reference_gate import MODES, MSD
from train_reference_gate import SEED, sample, training_bank

DATASETS = (MSD, 'brats')
STEPS = 2800


def train(dataset):
    checkpoint = RESULT / f'{dataset}.pt'
    if checkpoint.exists() and checkpoint.with_suffix('.json').exists():
        profile(dataset, active=True)
        return
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(SEED)
    cases, volumes = training_bank(dataset, rng)
    preset = profile(dataset)
    asset = preset['assets']['calibrator']
    base = impl.domain_codec.Calibrator()
    base.load_state_dict(torch.load(asset['path'], map_location='cpu', weights_only=True))
    base = base.eval().to('cuda', memory_format=torch.channels_last)
    model = DetailGate().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    ranks = [np.argsort(impl.vc.slice_order(v.shape[1], preset['settings']['spacing'])) for v in volumes]
    print('training subjects', dataset, cases, flush=True)
    start = perf_counter()
    metrics = []
    for step in range(1, STEPS + 1):
        level = int(rng.choice(4, p=[.76, .185, .045, .01]))
        stage = int(rng.random() < 2/3)
        slot = int(rng.integers(1, len(MODES[dataset])))
        planes, target, refs, select = sample(volumes, ranks, rng, level, stage, slot)
        planes = planes.float().contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            mean, scale = base(planes, level, stage)
            baseline = (target - mean)[select]
            normalizer = (12. + 32. * scale[select].exp()).clamp_max(128.)
        detail = model(planes, mean, refs[:, :slot], level, stage, slot)[select]
        rounded = detail + (torch.round(detail / QUANT) * QUANT - detail).detach()
        fitted = baseline - rounded
        loss = (torch.log1p(fitted.abs() / normalizer) + .00025 * detail.abs()).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        with torch.no_grad():
            proxy_delta = (torch.log1p(fitted.abs() / normalizer) - torch.log1p(baseline.abs() / normalizer)).mean()
            metrics.append(proxy_delta)
        if step % 400 == 0:
            delta = float(torch.stack(metrics).mean())
            if not np.isfinite(delta):
                raise ValueError(f'Nonfinite training proxy for {dataset}')
            print('training', dataset, step, 'proxy delta', round(delta, 6),
                  'seconds', round(perf_counter()-start, 1), flush=True)
            metrics.clear()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix('.part')
    torch.save({k: v.detach().cpu().half() for k, v in model.state_dict().items()}, temporary)
    temporary.replace(checkpoint)
    write(checkpoint.with_suffix('.json'), dict(dataset=dataset, train_cases=cases, seed=SEED, steps=STEPS,
          sha256=digest(checkpoint), bytes=checkpoint.stat().st_size, base_sha256=asset['sha256'],
          parameters=sum(p.numel() for p in model.parameters()), training_seconds=perf_counter()-start,
          source_sha256=digest(Path(__file__))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    args = parser.parse_args()
    initialize()
    for dataset in args.datasets:
        train(dataset)
