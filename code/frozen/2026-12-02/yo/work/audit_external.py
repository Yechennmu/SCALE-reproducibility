"""Measure the A6 input distribution and MED/explicit-support behavior on training data."""
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from zipfile import ZipFile

from evaluate_external import ARCHIVES, OUT, RELEASE_ROOT, a6, codec_release, load_volume, lock_split, np

SETTINGS = codec_release()["datasets"]["trabit"]["settings"]
EDGES = SETTINGS["edges"]


class Summary:
    def __init__(self):
        self.voxels = np.zeros(65536, dtype=np.int64)
        self.errors = np.zeros(65536, dtype=np.int64)
        self.edges = np.zeros(len(EDGES) + 1, dtype=np.int64)
        self.mask_bits = 0
        self.count = 0
        self.sample = []

    def add(self, source, name, analyze_coding):
        self.count += 1
        for plane in source:
            hist = np.bincount(plane.astype(np.int32).ravel() + 32768)
            self.voxels[:len(hist)] += hist
        if not analyze_coding:
            return
        self.sample.append(name)
        self.mask_bits += 8 * len(a6.impl.mask_pack(source != 0))
        for z in (len(source) // 3, 2 * len(source) // 3):
            for level, _, stage, positions in a6.impl.vc.flat._layout(tuple(source.shape[1:]), SETTINGS["levels"])[1]:
                stride = 1 << level
                plane = source[z, ::stride, ::stride]
                pixels = plane[tuple(positions.T)]
                present = pixels != 0
                targets = pixels[present]
                if not targets.size:
                    continue
                causal = a6.impl.med_neighbors(plane, positions[present], stage)
                predicted = a6.impl.med_prediction(*causal)
                residuals = np.abs(targets - predicted)
                hist = np.bincount(residuals)
                self.errors[:len(hist)] += hist
                self.edges += np.bincount(np.searchsorted(EDGES, predicted, side="right"), minlength=len(self.edges))


def percentiles(hist, offset=0):
    counts = np.cumsum(hist)
    return (np.searchsorted(counts, np.ceil(counts[-1] * np.array([.01, .05, .50, .95, .99]))) + offset).tolist()


def pack(rows, sample_mask_voxels):
    total = rows.voxels.sum()
    nonzero = rows.voxels.copy()
    nonzero[32768] = 0
    q = percentiles(nonzero, -32768)
    dominant = np.argsort(rows.voxels)[-4:][::-1]
    residual_counts = rows.errors.sum()
    return {
        "volumes": rows.count,
        "voxels": int(total),
        "zero_pct": 100 * rows.voxels[32768] / total,
        "negative_pct": 100 * rows.voxels[:32768].sum() / total,
        "dominant_values_and_pct": [[int(i) - 32768, 100 * rows.voxels[i] / total] for i in dominant],
        "raw_nonzero_quantiles_1_5_50_95_99": q,
        "network_nonzero_quantiles_1_5_50_95_99": [(value - 900) / 512 for value in q],
        "sample_mask_bpv": rows.mask_bits / sample_mask_voxels,
        "sample_volumes": rows.sample,
        "sample_actual_med_n": int(residual_counts),
        "sample_med_abs_error_mean": float(rows.errors @ np.arange(65536) / residual_counts),
        "sample_med_abs_error_quantiles_1_5_50_95_99": percentiles(rows.errors),
        "sample_med_group_pct": (rows.edges * (100 / residual_counts)).tolist(),
    }


def rank(value):
    return sha256(f"a6-domain-audit:42:{value}".encode()).digest()


def main():
    by_dataset = defaultdict(Summary)
    mask_voxels = defaultdict(int)
    with ExitStack() as stack:
        archives = {name: stack.enter_context(ZipFile(path)) for name, path in ARCHIVES.items()}
        plan = lock_split(archives)
        for dataset, splits in plan.items():
            train = splits["train"]
            picks = set(sorted({job["case"] for job in train}, key=rank)[:12])
            for i, job in enumerate(train, 1):
                source, _ = load_volume(archives[dataset], job)
                sample = job["case"] in picks
                by_dataset[dataset].add(source, job["member"], sample)
                if sample:
                    mask_voxels[dataset] += source.size
                if i % 250 == 0 or i == len(train):
                    print(f"{dataset} {i}/{len(train)} training volumes audited", flush=True)
    trabit_dir = RELEASE_ROOT / "work/trabit-m2/cache"
    trabit = sorted(a6.read(trabit_dir / "split.json")["train"], key=rank)[:12]
    for case in trabit:
        name = f"{case:08d}.npy"
        source = np.load(trabit_dir / name, allow_pickle=False)
        by_dataset["trabit"].add(source, name, True)
        mask_voxels["trabit"] += source.size
    result = {
        "sampling": "MRNet and CT intensity statistics cover all training volumes. Codec measurements use "
                    "SHA-256-ranked 12 training cases each, with all MRNet views. TRABIT uses its 12 sampled training volumes. "
                    "Mask bits use full volumes. MED measurements use two slices per volume across all coded polyphase levels.",
        "group_edges": EDGES,
        "domains": {dataset: pack(data, mask_voxels[dataset]) for dataset, data in by_dataset.items()},
    }
    a6.write(OUT / "input-audit.json", result)
    for dataset, row in result["domains"].items():
        print(dataset, {key: value for key, value in row.items() if key != "sample_volumes"}, flush=True)


if __name__ == "__main__":
    main()

