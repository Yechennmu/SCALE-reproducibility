"""Fit a fresh MaskLink A6 calibrator using only official CHAOS CT training data."""
from contextlib import ExitStack
import os
import sys
from zipfile import ZipFile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from chaos_ct_data import ARCHIVES, OUTPUT, ROOT, jobs, load

REFERENCE_WORK = ROOT.parent.parent / "2026-12-02" / "yo" / "work"
sys.path.insert(0, str(REFERENCE_WORK))
import train_external as trainer

a6 = trainer.a6
np = trainer.np
DATASET = "ct"
PROFILE = "CHAOS-v1.03 CT official train, raw DICOM 16-bit words"
BANK = ROOT / "work" / "chaos-ct-patches.npy"
CHECKPOINT_DIR = OUTPUT / "checkpoints"


def lock_split():
    with ExitStack() as stack:
        partitions = {split: jobs(stack.enter_context(ZipFile(path)), split) for split, path in ARCHIVES.items()}
    if {job["case"] for job in partitions["train"]} & {job["case"] for job in partitions["test"]}:
        raise ValueError("Official CT patient partitions overlap")
    for split in partitions:
        for job in partitions[split]:
            job["slices"] = [list(entry) for entry in job["slices"]]
    manifest = OUTPUT / "split.json"
    a6.write(manifest, partitions, immutable=True)
    return partitions, a6.digest(manifest)


def patch_bank(training, split_hash):
    shape = (len(training), 4, trainer.PATCHES[DATASET], 5, trainer.SIDE, trainer.SIDE)
    proof = BANK.with_suffix(".json")
    settings = {"split_sha256": split_hash, "shape": list(shape), "seed": trainer.SEED,
                "input": PROFILE, "loader_sha256": a6.digest(ROOT / "work" / "chaos_ct_data.py"),
                "sampler_sha256": a6.digest(REFERENCE_WORK / "train_external.py")}
    if not (BANK.exists() and proof.exists() and a6.read(proof)["settings"] == settings
            and a6.read(proof)["bank_sha256"] == a6.digest(BANK)):
        temp = BANK.with_suffix(".part")
        bank = np.lib.format.open_memmap(temp, mode="w+", dtype="<i2", shape=shape)
        with ZipFile(ARCHIVES["train"]) as archive:
            for i, job in enumerate(training):
                source = load(archive, job)
                bank[i] = trainer.volume_patches(source.view("<i2"), DATASET, job)
                print(f"Training patches {i + 1}/{len(training)} case={job['case']} "
                      f"shape={source.shape} dtype={source.dtype.str}", flush=True)
        bank.flush()
        del bank
        temp.replace(BANK)
        a6.write(proof, {"settings": settings, "bank_sha256": a6.digest(BANK)})
    bank = np.load(BANK, mmap_mode="r", allow_pickle=False)
    if bank.shape != shape or bank.dtype.str != "<i2":
        raise ValueError("Unexpected A6 patch bank representation")
    return bank


def main():
    partitions, split_hash = lock_split()
    training = partitions["train"]
    trainer.BATCH = len(training)
    trainer.PATCHES[DATASET] = 64
    bank = patch_bank(training, split_hash)
    trainer.train(DATASET, training, None, split_hash, a6.digest(a6.RELEASE),
                  bank_override=bank, checkpoint_dir=CHECKPOINT_DIR, profile=PROFILE)


if __name__ == "__main__":
    main()
