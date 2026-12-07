"""Evaluate a candidate checkpoint using the frozen M2 coding parameters."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import evaluate_mri_flat
from medlossless import codec_mri_flatfinal


def main():
    if "--help" in sys.argv or "-h" in sys.argv:
        evaluate_mri_flat.main()
        return

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--flair-ablation", choices=("no-mask", "single-scale"))
    parser.add_argument("--action", choices=("encode", "decode"))
    args, _ = parser.parse_known_args()
    # Scope the alternate checkpoint hash to this trial and its worker processes.
    codec_mri_flatfinal.FROZEN_M2_CHECKPOINT_SHA256 = sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.action is None:
        levels = "0" if args.flair_ablation == "single-scale" else "4"
        sys.argv.extend(("--flat-final", "--group", "0", "--levels", levels, "--entropy", "no-anchor-rice"))
    evaluate_mri_flat.__file__ = __file__
    evaluate_mri_flat.main()


if __name__ == "__main__":
    main()
