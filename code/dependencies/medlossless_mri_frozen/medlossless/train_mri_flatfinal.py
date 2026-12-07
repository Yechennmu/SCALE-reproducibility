"""Train Flat-Final successors on the active MED Rice symbols."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from .brain_mask import extract_and_smooth_brain_mask
from .codec_mri_flat import MriFlatModel, phase_context, phase_features
from .codec_mri_flatfinal import CLOSING_RADIUS
from .codec_mri_v2 import VALUE_SCALE, _base_scale
from .polyphase import stage_positions
from .train_mri_flat import DEFAULT_IDS, load_case, train


PREDECESSORS = {"m2flat": ("m1v2", "m1flat"), "m3flat": ("m2flat",)}
ADDED_PARAMETERS = {"m2flat": "gate_cross_head.", "m3flat": "scale_prior."}


@lru_cache(maxsize=52)
def _case(cache_dir, case_id):
    t1, t2, flair = load_case(cache_dir, case_id)
    mask = extract_and_smooth_brain_mask(t1, closing_radius=CLOSING_RADIUS)
    return t1, t2, flair, mask


def sample_from_descriptor(cache_dir, case_id, descriptor, variant, value_scale):
    t1, t2, flair, mask = _case(cache_dir, case_id)
    layer, level, stage = (descriptor[key] for key in ("layer", "level", "stage"))
    stride = 1 << level
    foreground = mask[layer, ::stride, ::stride]
    # Train on foreground only, with the same zero background used by the decoder.
    work = np.where(foreground, flair[layer, ::stride, ::stride], 0)
    refs = tuple(volume[layer, ::stride, ::stride] for volume in (t1, t2))
    previous = None
    if variant == "m3flat":
        previous = np.where(mask[layer - 1, ::stride, ::stride], flair[layer - 1, ::stride, ::stride], 0)
    positions = stage_positions(work.shape)[stage == "B"]
    positions = positions[foreground[positions[:, 0], positions[:, 1]]]
    flat, med, values, valid = phase_context(work, positions, stage, previous)
    active = ~flat
    positions = positions[active]
    rows, cols = positions.T
    residual = work[rows, cols].astype(np.int64) - med[active]
    features, causal = phase_features(work, stage, refs, previous, value_scale)
    return features, causal, positions, residual, _base_scale(values[active], valid[active])


def warm_model(variant, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["variant"] not in PREDECESSORS[variant]:
        raise ValueError(f"{variant} requires its Flat-Final predecessor checkpoint")
    config = checkpoint.get("config", {})
    model = MriFlatModel(variant, int(config.get("hidden", 32)), float(config.get("value_scale", VALUE_SCALE)))
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    added = {key for key in model.state_dict() if key.startswith(ADDED_PARAMETERS[variant])}
    if set(missing) != added or unexpected:
        raise ValueError(f"{variant} predecessor weights do not match the shared model")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(PREDECESSORS), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--ids-json", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--init-from", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--device", default="cuda:0")
    results = train(parser.parse_args(), sample=sample_from_descriptor, warm_model=warm_model)
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
