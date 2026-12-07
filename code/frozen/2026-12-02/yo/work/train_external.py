"""Train the A6 calibration network from scratch on the locked training volumes."""
from contextlib import ExitStack
from hashlib import sha256
import math
import os
from time import perf_counter
from zipfile import ZipFile

from evaluate_external import ARCHIVES, INITIALIZATION, OUT, STATE, PRESETS, SEED, a6, codec_release, load_volume, lock_split
from train import targets

np = a6.impl.np
torch = a6.impl.torch
STEPS = 4200
BATCH = 24
SIDE = 32
LR_START = .001
LR_END = .00008
LEVEL_PROBABILITIES = [.73, .20, .055, .015]
PATCHES = {"mrnet": 2, "ct": 16}


def volume_patches(source, dataset, job):
    token = f"{SEED}:{dataset}:{job['member']}".encode()
    rng = np.random.default_rng(int.from_bytes(sha256(token).digest()[:8], "little"))
    coords = np.argwhere(source[::2, ::8, ::8] != 0) * [2, 8, 8]
    if len(coords) == 0:
        raise ValueError(f"Empty patch support in {job['member']}")
    patches = np.zeros((4, PATCHES[dataset], 5, SIDE, SIDE), dtype="<i2")
    for level, boxes in enumerate(patches):
        stride = 1 << level
        height, width = source[:, ::stride, ::stride].shape[1:]
        for box in boxes:
            # Even starts preserve the global polyphase lattice.
            z, y, x = coords[rng.integers(len(coords))]
            y = int(np.clip(y // stride - SIDE // 2, 0, height - SIDE)) // 2 * 2
            x = int(np.clip(x // stride - SIDE // 2, 0, width - SIDE)) // 2 * 2
            region = np.s_[y * stride:(y + SIDE) * stride:stride, x * stride:(x + SIDE) * stride:stride]
            for j in range(5):
                neighbor = z + j - 2
                if 0 <= neighbor < len(source):
                    box[j] = source[neighbor][region]
    return patches


def build_cache(dataset, jobs, archive, split_hash):
    path = STATE / f"{dataset}-train-patches.npy"
    info_path = path.with_suffix(".json")
    state = {"split_sha256": split_hash, "seed": SEED, "patches_per_level": PATCHES[dataset],
             "members": len(jobs), "sampler": "native-volume patches on four polyphase levels"}
    shape = (len(jobs), 4, PATCHES[dataset], 5, SIDE, SIDE)
    existing = STATE.parent / "masklink-a6" / path.name
    for candidate in (path, existing):
        metadata = candidate.with_suffix(".json")
        if candidate.exists() and metadata.exists() and a6.read(metadata) == state:
            array = np.load(candidate, mmap_mode="r", allow_pickle=False)
            if array.dtype.str == "<i2" and array.shape == shape:
                print(f"{dataset} loaded {len(jobs)} volumes of training patches", flush=True)
                return array
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    bank = np.lib.format.open_memmap(temporary, mode="w+", dtype="<i2", shape=shape)
    for i, job in enumerate(jobs, 1):
        source, _ = load_volume(archive, job)
        bank[i - 1] = volume_patches(source, dataset, job)
        if i == 1 or i % 250 == 0 or i == len(jobs):
            print(f"{dataset} training cache {i}/{len(jobs)} volumes", flush=True)
    bank.flush()
    del bank
    temporary.replace(path)
    a6.write(info_path, state)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def train(dataset, jobs, archive, split_hash, release_hash, *,
          bank_override=None, checkpoint_dir=None, model_factory=None, profile=None):
    settings = codec_release()["datasets"]["trabit"]["settings"]
    if checkpoint_dir is None:
        checkpoint_dir = OUT / "checkpoints"
    checkpoint = checkpoint_dir / f"{dataset}-calibrator.pt"
    proof = checkpoint.with_suffix(".json")
    protocol = {"split_sha256": split_hash, "release_sha256": release_hash,
                "initialization": INITIALIZATION, "pretrained_checkpoint": None,
                "steps": STEPS, "seed": SEED,
                "batch_size": BATCH, "expected_train_volumes": len(jobs),
                "patches_per_level_per_volume": PATCHES[dataset],
                "sampling_level_probabilities": LEVEL_PROBABILITIES,
                "optimizer": "AdamW, 1e-3 to 8e-5 cosine decay, weight decay 1e-4",
                "loss": "Quantized Laplace proxy with auxiliary L1, inherited from MaskLink A6 IXI refit",
                "checkpoint_selection": "Fixed final training step, chosen before evaluation."}
    if profile is not None:
        protocol["diagnostic_profile"] = profile
    a6.write(checkpoint.parent / f"{dataset}-protocol.json", protocol, immutable=True)
    if checkpoint.exists() and proof.exists():
        metadata = a6.read(proof)
        if any(metadata.get(key) != value for key, value in protocol.items()) or a6.digest(checkpoint) != metadata.get("sha256"):
            raise ValueError(f"Existing checkpoint differs from the locked protocol for {dataset}")
        return
    bank = build_cache(dataset, jobs, archive, split_hash) if bank_override is None else bank_override
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(SEED)
    model = (model_factory or a6.impl.domain_codec.Calibrator)()
    initial_weights = weights_fingerprint(model)
    print(f"{dataset} random initialization seed={SEED} sha256={initial_weights}", flush=True)
    model.cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_START, weight_decay=.0001)
    amp = torch.amp.GradScaler("cuda")
    quant = settings["quant_step"]
    bins = settings["scale_bins"]
    permutation = rng.permutation(len(jobs))
    cursor = 0
    seen = set()
    metrics = []
    history = []
    start = perf_counter()
    for step in range(1, STEPS + 1):
        level = int(rng.choice(4, p=LEVEL_PROBABILITIES))
        phase = int(rng.random() < .65)
        if cursor + BATCH > len(jobs):
            next_order = rng.permutation(len(jobs))
            remaining = BATCH - (len(jobs) - cursor)
            ids = np.concatenate((permutation[cursor:], next_order[:remaining]))
            permutation, cursor = next_order, remaining
        else:
            ids = permutation[cursor:cursor + BATCH]
            cursor += BATCH
        seen.update(map(int, ids))
        patch_ids = rng.integers(PATCHES[dataset], size=BATCH)
        block = torch.from_numpy(bank[ids, level, patch_ids]).cuda().float()
        partial, observed, mask, _ = targets(block, phase)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = LR_END + (LR_START - LR_END) * (1 + math.cos(math.pi * step / STEPS)) / 2
        with torch.autocast("cuda", dtype=torch.float16):
            center, scale = model(partial, level, phase)
        integer_center = torch.floor(center / quant + .5) * quant
        centered = center + (integer_center - center).detach()
        index = torch.floor(5. + bins * scale + .5).clamp(0, 10)
        quant_scale = scale + ((index - 5.) / bins - scale).detach()
        error = (centered - observed).abs() / 64.
        loss = ((quant_scale + error * torch.exp(-quant_scale) + .075 * (center - observed).abs() / 64.)
                * mask).sum() / mask.sum().clamp_min(1)
        amp.scale(loss).backward()
        amp.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        amp.step(optimizer)
        amp.update()
        metrics.append(loss.detach())
        if step == 1 or step % 300 == 0:
            value = float(torch.stack(metrics).mean())
            if not math.isfinite(value):
                raise ValueError(f"{dataset} training loss became nonfinite")
            row = {"step": step, "loss": value, "train_volumes_seen": len(seen),
                   "seconds": perf_counter() - start}
            metrics.clear()
            history.append(row)
            print(f"{dataset} train {step}/{STEPS} loss={value:.6f} "
                  f"train_volumes_seen={len(seen)} seconds={row['seconds']:.1f}", flush=True)
    if len(seen) != len(jobs):
        raise ValueError(f"{dataset} training failed to cover its complete split")
    final_weights = weights_fingerprint(model)
    if final_weights == initial_weights:
        raise ValueError(f"{dataset} training did not update the model parameters")
    temporary = checkpoint.with_suffix(".pt.part")
    torch.save({key: value.detach().half().cpu() for key, value in model.state_dict().items()}, temporary)
    os.replace(temporary, checkpoint)
    a6.write(proof, {**protocol, "sha256": a6.digest(checkpoint), "history": history,
                     "initial_parameter_sha256": initial_weights, "final_parameter_sha256": final_weights,
                     "train_volumes_seen": len(seen)})
    print(f"{dataset} trained checkpoint verified {a6.digest(checkpoint)}", flush=True)


def weights_fingerprint(model):
    checksum = sha256()
    for name, value in model.state_dict().items():
        checksum.update(name.encode("utf-8"))
        checksum.update(value.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def main():
    a6.impl.vc.pilot.initialize()
    with ExitStack() as stack:
        archives = {name: stack.enter_context(ZipFile(path)) for name, path in ARCHIVES.items()}
        split = lock_split(archives)
        split_hash = a6.digest(OUT / "split.json")
        release_hash = a6.digest(a6.RELEASE)
        print("Locked training and test partitions. Starting MaskLink A6 from scratch.", flush=True)
        for dataset in PRESETS:
            train(dataset, split[dataset]["train"], archives[dataset], split_hash, release_hash)
            torch.cuda.empty_cache()
    run_after_training()


def run_after_training():
    # The test entry point initializes its own CPU/GPU runtime and does not import training state.
    import subprocess
    import sys
    from pathlib import Path
    from evaluate_external import RELEASE_ROOT
    script = Path(__file__).with_name("evaluate_external.py")
    subprocess.run([sys.executable, "-B", "-u", str(script), "test"], cwd=RELEASE_ROOT, check=True)


if __name__ == "__main__":
    main()

