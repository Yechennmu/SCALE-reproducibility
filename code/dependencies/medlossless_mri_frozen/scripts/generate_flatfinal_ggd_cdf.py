"""Freeze the GGD beta=0.7 CDF table used by Flat-Final."""

from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from medlossless.flatfinal_rans import build_residual_arrays


if __name__ == "__main__":
    scales, cdf, lengths, offsets = build_residual_arrays(0.7)
    np.savez_compressed(root / "medlossless/flatfinal_ggd_cdf.npz",
                        scales=scales, cdf=cdf, lengths=lengths, offsets=offsets)
