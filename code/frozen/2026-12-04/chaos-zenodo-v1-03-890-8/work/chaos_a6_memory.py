"""Bound the released A6 encoder's workspace for long CT series."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from chaos_a6_train import a6, np

impl = a6.impl
BLOCK = 8192
FIT_THREADS = 4


def disk_entries(source, predictor, folder, arrays):
    stride = 1 << predictor.settings["levels"]
    coarse = source[:, ::stride, ::stride].copy()
    start = impl.perf_counter()
    packets = [bytes([method]) + payload
               for method, payload in (impl.vc.encode_coarse(plane, 32768, "minimum") for plane in coarse)]
    coarse_seconds = impl.perf_counter() - start
    entries = []
    for index, entry in enumerate(impl.phases(predictor, coarse, source)):
        path = folder / f"{index:04}.npy"
        np.save(path, entry[1], allow_pickle=False)
        mapped = np.load(path, mmap_mode="r", allow_pickle=False)
        arrays.append(mapped)
        entries.append((entry[0], mapped, *entry[2:]))
    return packets, entries, coarse_seconds


def bounded_fit(entries, cfg):
    """Apply the codec's Huber IRLS fit in bounded blocks per stratum."""
    width = entries[0][1].shape[1]
    coefficients = np.zeros((18 * 2 * (1 + len(cfg["edges"])), width))
    ridge = cfg["ridge"] * np.eye(width)
    stride = cfg["fit_stride"]
    strata = defaultdict(list)
    for prediction, features, spread, detail, symbols, _, phase, *_ in entries:
        ids = impl.vc.groups(prediction[::stride], phase, detail[::stride], cfg)
        order = np.argsort(ids, kind="stable")
        groups, starts = np.unique(ids[order], return_index=True)
        for group, positions in zip(groups, np.split(order, starts[1:])):
            strata[group].append((features, spread, symbols, (positions * stride).astype("i4")))

    def fit_group(group):
        value = np.zeros(width)
        for _ in range(cfg["iterations"]):
            normal = ridge.copy()
            right = np.zeros(width)
            for features, spread, symbols, indices in strata[group]:
                for start in range(0, len(indices), BLOCK):
                    rows = indices[start:start + BLOCK]
                    scale = cfg["floor"] + cfg["spread"] * spread[rows]
                    a = features[rows] / scale[:, None]
                    b = symbols[rows] / scale
                    weights = np.minimum(1, cfg["huber"] / np.maximum(abs(b - a @ value), 1e-8))
                    normal += (a.T * weights) @ a
                    right += a.T @ (b * weights)
            value = np.linalg.solve(normal, right)
        return group, value

    # Each stratum has its own coefficients, so its accumulation order is independent.
    groups = sorted(strata, key=lambda group: -sum(len(frame[-1]) for frame in strata[group]))
    with ThreadPoolExecutor(FIT_THREADS) as pool:
        for group, value in pool.map(fit_group, groups):
            coefficients[group] = value
    return np.clip(np.rint(coefficients * 128), -2048, 2048).astype("<i2")


@contextmanager
def prepared_for_large(source, predictor, directory):
    with TemporaryDirectory(prefix="a6-fit-", dir=directory) as folder:
        mappings = []
        try:
            prepared = disk_entries(source, predictor, Path(folder), mappings)
            print("Fitting whole-volume A6 coefficients with bounded memory", flush=True)
            start = impl.perf_counter()
            fit = {"coef": bounded_fit(prepared[1], predictor.settings)}
            fit_seconds = impl.perf_counter() - start
            print(f"Whole-volume coefficient fit finished in {fit_seconds:.1f}s", flush=True)
            yield prepared, fit, fit_seconds
        finally:
            for array in mappings:
                array._mmap.close()
