"""Training-only holdout selection, normalization statistics, and matched A6 fits."""
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
from struct import Struct
from zipfile import ZipFile

from evaluate_external import ARCHIVES, OUT as FORMAL, a6, codec_release, input_plan, load_volume, np
from train_external import build_cache, train, torch

OUT = FORMAL.parent / "masklink-a6-diagnostics"
NORMALIZATION = Struct("<dd")
PANELS = ("mrnet", "ct")
CASES_PER_DATASET = 2
TRAIN_LABEL = {"mrnet": ("M0", "M1"), "ct": ("C0", "C1")}
ARMS = {"M0": ("mrnet", "M0", 0), "M1": ("mrnet", "M1", 0),
        "C0": ("ct", "C0", 0), "C1": ("ct", "C1", 0),
        "C2": ("ct", "C0", -2048), "C3": ("ct", "C1", -2048)}

BaseCalibrator = a6.impl.domain_codec.Calibrator
F = torch.nn.functional


class DomainCalibrator(BaseCalibrator):
    """Use normalized feature channels with the same raw-unit output baseline."""
    def __init__(self, normalization):
        super().__init__()
        self.location, self.scale = normalization

    def forward(self, planes, level, stage):
        valid = (planes != 0).float()
        raw = (planes.float() - 900.) * valid / 512.
        centered = (planes.float() - self.location) * valid / self.scale
        denominator = F.avg_pool2d(valid.sum(1, keepdim=True), 3, stride=1, padding=1).clamp_min(.01)
        baseline = F.avg_pool2d(raw.sum(1, keepdim=True), 3, stride=1, padding=1) / denominator
        smoothed = F.avg_pool2d(centered.sum(1, keepdim=True), 3, stride=1, padding=1) / denominator
        spatial = torch.ones_like(smoothed)
        inputs = torch.cat((centered, valid, smoothed, spatial * (level / 3.), spatial * stage), dim=1)
        features = F.leaky_relu(self.stem(inputs), .1)
        for block in self.blocks:
            features = F.leaky_relu(features + .3 * block(features), .1)
        out = self.head(features).float()
        return 900. + 512. * baseline[:, 0] + 256. * out[:, 0], out[:, 1].clamp(-3, 3)


def rank(dataset, case):
    return sha256(f"a6-constant-support-diagnostic-v1:42:{dataset}:{case}".encode()).digest()


def lock_plan(archives):
    full = input_plan(archives)
    if full != a6.read(FORMAL / "split.json")["datasets"]:
        raise ValueError("Archive membership differs from the locked experiment")
    result = {}
    for dataset, splits in full.items():
        training = splits["train"]
        cases = sorted({job["case"] for job in training}, key=partial(rank, dataset))
        dev = set(cases[:CASES_PER_DATASET])
        fit = [job for job in training if job["case"] not in dev]
        development = [job for job in training if job["case"] in dev]
        test = {job["case"] for job in splits["test"]}
        if dev & test or dev & {job["case"] for job in fit}:
            raise ValueError("Case overlap")
        result[dataset] = {"development_cases": sorted(dev), "fit_cases": len(cases) - len(dev),
                           "fit": fit, "development": development}
    a6.write(OUT / "protocol.json", {
        "formal_split_sha256": a6.digest(FORMAL / "split.json"),
        "formal_test_exposure": "An earlier fine-tuning run and the current reference run have seen the formal cohort.",
        "release_sha256": a6.digest(a6.RELEASE),
        "selection": "First two cases per dataset by SHA-256 seeded rank in the original training split.",
        "normalize": "Nonzero fit-only voxel median and half the P5-P95 span. Two float64 shared parameters.",
        "support": "CT constant -2048, selected by prior CT-2 audit. C2/C3 share C0/C1 weights respectively.",
        "arms": {key: list(value) for key, value in ARMS.items()},
        "datasets": result,
    }, immutable=True)
    return full, result


def normalization_for(dataset, fit, archive):
    path = OUT / f"{dataset}-normalization.bin"
    proof = path.with_suffix(".json")
    protocol_hash = a6.digest(OUT / "protocol.json")
    if path.exists() and proof.exists():
        metadata = a6.read(proof)
        if metadata["protocol_sha256"] != protocol_hash or metadata["sha256"] != a6.digest(path):
            raise ValueError("Normalization does not match this fit partition")
        return NORMALIZATION.unpack(path.read_bytes())
    counts = np.zeros(65536, dtype=np.int64)
    for i, job in enumerate(fit, 1):
        source, _ = load_volume(archive, job)
        for plane in source:
            hist = np.bincount(plane.astype(np.int32).ravel() + 32768)
            counts[:len(hist)] += hist
        if i % 500 == 0 or i == len(fit):
            print(f"{dataset} normalization {i}/{len(fit)} fit volumes", flush=True)
    counts[32768] = 0
    cumulative = counts.cumsum()
    low, location, high = map(int, np.searchsorted(cumulative, np.ceil(cumulative[-1] * np.array([.05, .5, .95]))) - 32768)
    scale = max(1., (high - low) / 2.)
    a6.atomic_data(path, NORMALIZATION.pack(location, scale))
    a6.write(proof, {"protocol_sha256": protocol_hash, "fit_volumes": len(fit),
                     "nonzero_voxels": int(cumulative[-1]), "p5": low, "median": location, "p95": high,
                     "location": location, "scale": scale, "bytes": path.stat().st_size, "sha256": a6.digest(path)})
    print(f"{dataset} normalization location={location} scale={scale}", flush=True)
    return location, scale


class FitBank:
    """Project fit-only batch indices into the raw patch array from the same archive."""
    def __init__(self, bank, indices):
        self.bank = bank
        self.indices = indices

    def __getitem__(self, key):
        ids, level, patch = key
        return self.bank[self.indices[ids], level, patch]


def prepare():
    a6.impl.vc.pilot.initialize()
    codec_release()
    with ExitStack() as stack:
        archives = {name: stack.enter_context(ZipFile(path)) for name, path in ARCHIVES.items()}
        full, plan = lock_plan(archives)
        protocol_hash = a6.digest(OUT / "protocol.json")
        release_hash = a6.digest(a6.RELEASE)
        full_hash = a6.digest(FORMAL / "split.json")
        for dataset, partition in plan.items():
            fit = partition["fit"]
            norm = normalization_for(dataset, fit, archives[dataset])
            bank = build_cache(dataset, full[dataset]["train"], archives[dataset], full_hash)
            lookup = {job["member"]: i for i, job in enumerate(full[dataset]["train"])}
            picked = FitBank(bank, np.array([lookup[job["member"]] for job in fit]))
            for i, arm in enumerate(TRAIN_LABEL[dataset]):
                factory = partial(DomainCalibrator, norm) if i else BaseCalibrator
                model = factory()
                parameters = sum(p.numel() for p in model.parameters())
                if parameters != 213602:
                    raise ValueError("Parameter count differs from A6")
                profile = {"arm": arm, "fit_cases": partition["fit_cases"], "parameters": parameters,
                           "normalization": list(norm) if i else None,
                           "normalization_sha256": a6.digest(OUT / f"{dataset}-normalization.bin") if i else None}
                train(dataset, fit, archives[dataset], protocol_hash, release_hash, bank_override=picked,
                      checkpoint_dir=OUT / "checkpoints" / arm, model_factory=factory, profile=profile)
                print(f"trained {arm}", flush=True)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    prepare()

