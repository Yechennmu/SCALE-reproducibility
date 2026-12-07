from pathlib import Path

from medlossless.laplace_rans import _build_arrays
import numpy as np


scales, cdf, lengths, offsets = _build_arrays()
np.savez_compressed(Path(__file__).parents[1] / "medlossless" / "lap_cdf.npz", scales=scales, cdf=cdf, lengths=lengths, offsets=offsets)
