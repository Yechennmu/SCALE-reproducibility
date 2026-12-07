"""Re-run the published CT codec on four frozen MRI panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work/mri-transfer"
OUT = ROOT / "outputs/mri-transfer"
RELEASE = ROOT / "outputs/mosmeddata-ct-460/ct-causal-codec.zip"
ORIGINAL = ROOT.parents[1] / "2026-11-25/trabit"
A6 = ORIGINAL / "outputs/masklink-a6"
CODEC = WORK / "published-codec"
sys.path.insert(0, str(CODEC))

import ct_lattice
import imagecodecs
import nibabel as nib
import numpy as np

sys.path.insert(1, str(ORIGINAL / "outputs/brats-ixi-round3"))
from data import load_volume

MSD_DIR = Path("D:/chenye/data/MSD-Task01/imagesTs")
MSD_MODALITIES = ("flair", "t1", "t1ce", "t2")
FRAME = struct.Struct("<I")
JXL_HEAD = struct.Struct("<8sI")
TYPE = struct.Struct("<8sB")
DATASETS = {"msd": "MSD Task01", "brats": "BraTS 2021", "ixi": "IXI", "trabit": "TRABIT"}


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def plan():
    pilot = read_csv(A6 / "pilot-volumes.csv")
    full = read_csv(A6 / "full-volumes.csv")
    msd_dir = A6 / "msd-test266"
    protocol = json.loads((msd_dir / "protocol.json").read_bytes())
    msd = read_csv(msd_dir / "volumes.csv")
    study = [row for row in pilot if row["dataset"] in ("ixi", "trabit")
             or row["dataset"] == "brats" and row["case"] in ("BraTS2021_00094", "BraTS2021_01499")]
    study.extend(row for row in full if row["dataset"] == "brats" and row["case"] == "BraTS2021_00016")
    jobs = [{"dataset": r["dataset"], "case": r["case"], "modality": r["modality"],
             "source_sha256": r["sha256"], "expected_voxels": int(r["voxels"]),
             "prior_a6_bytes": int(r["bytes"]), "prior_jpegxl_bytes": int(r["jpegxl_bytes"])}
            for r in study if r["exact"] == "True"]
    jobs.extend({"dataset":"msd", "case":r["case"], "modality":r["modality"],
                 "source_sha256":r["source_sha256"], "expected_voxels":int(r["voxels"]),
                 "prior_a6_bytes":int(r["bytes"]), "prior_jpegxl_bytes":None}
                for r in msd if r["case"] in protocol["cases"][:3] and r["exact"] == "True")
    counts = {d: (len({j["case"] for j in jobs if j["dataset"] == d}),
                  sum(j["dataset"] == d for j in jobs)) for d in DATASETS}
    if counts != {"msd":(3,12), "brats":(3,12), "ixi":(3,6), "trabit":(3,3)}:
        raise ValueError(f"Unexpected study panel {counts}")
    return sorted(jobs, key=lambda r:(list(DATASETS).index(r["dataset"]), r["case"], r["modality"]))


def load(job):
    dataset, case, mode = (job[key] for key in ("dataset","case","modality"))
    if dataset == "msd":
        image = nib.load(MSD_DIR / f"{case}.nii.gz")
        if image.dataobj.slope != 1 or image.dataobj.inter != 0:
            raise ValueError(f"Nonidentity scaling for {case}")
        source = np.ascontiguousarray(image.dataobj.get_unscaled()[...,MSD_MODALITIES.index(mode)].T)
        if (not np.all(np.isfinite(source)) or source.min() < 0 or source.max() > 65535
                or not np.array_equal(source, np.rint(source))):
            raise ValueError(f"Nonintegral or out-of-range MSD channel {case}/{mode}")
        canonical = source.astype("<u2")
        if canonical.astype(source.dtype).tobytes() != source.tobytes():
            raise ValueError(f"Native MSD bytes cannot be reconstructed at {case}/{mode}")
    elif dataset == "trabit":
        source = np.load(ORIGINAL / "work/trabit-m2/cache" / f"{int(case):08d}.npy",allow_pickle=False)
        canonical = np.ascontiguousarray(source)
    else:
        source = load_volume(dataset,case,mode)
        canonical = np.ascontiguousarray(source)
    if canonical.dtype.str not in ("<i2","<u2") or checksum(canonical) != job["source_sha256"] or canonical.size != job["expected_voxels"]:
        raise ValueError(f"Historical volume digest, dtype or size differs for {case}/{mode}")
    return canonical, source


def to_codec(words):
    # Modular translation makes MRI zero the codec's known -2048 support value.
    return (words.view("<u2") - np.uint16(2048)).view("<i2")


def from_codec(volume, dtype):
    return (volume.view("<u2") + np.uint16(2048)).view(dtype)


def jxl_encode(canonical):
    offset = 32768 if canonical.dtype.str == "<i2" else 0
    frames = [imagecodecs.jpegxl_encode((p.astype("i4")+offset).astype("u2"),
              lossless=True,bitspersample=16,numthreads=1) for p in canonical]
    return b"".join((JXL_HEAD.pack(b"JXL16LS1",len(frames)), *(FRAME.pack(len(f)) for f in frames), *frames))


def jxl_decode(data, dtype):
    magic, count = JXL_HEAD.unpack_from(data)
    if magic != b"JXL16LS1":
        raise ValueError("Invalid JPEG XL volume header")
    start = JXL_HEAD.size+FRAME.size*count
    offset = 32768 if dtype == "<i2" else 0
    images = []
    for (n,) in FRAME.iter_unpack(data[JXL_HEAD.size:start]):
        layer = imagecodecs.jpegxl_decode(data[start:start+n], numthreads=1)
        if layer.dtype != np.uint16 or layer.ndim != 2:
            raise ValueError("Invalid JPEG XL plane")
        images.append((layer.astype("i4")-offset).astype(dtype))
        start += n
    if start != len(data):
        raise ValueError("Invalid JPEG XL stream size")
    return np.stack(images)


def slot(job):
    return WORK / job["dataset"] / job["case"] / job["modality"]


def encode(job):
    directory = slot(job)
    if (directory/"encoded.json").is_file():
        return
    canonical,native = load(job)
    start = perf_counter()
    stream,_ = ct_lattice.encode(to_codec(canonical))
    elapsed = perf_counter() - start
    fmt = 1 if canonical.dtype.str == "<u2" else 0
    stream = TYPE.pack(b"MRICT001",fmt) + stream
    jpeg = jxl_encode(canonical)
    save(directory/"codec.stream", stream)
    save(directory/"jpegxl.stream", jpeg)
    record = dict(**job, shape=list(native.shape), source_dtype=native.dtype.str, coded_dtype=canonical.dtype.str,
                  native_sha256=checksum(native), voxels=int(canonical.size),
                  codec_bytes=len(stream), jpegxl_bytes=len(jpeg), codec_sha256=checksum(stream),
                  jpegxl_sha256=checksum(jpeg), encode_seconds=elapsed)
    save(directory/"encoded.json",json.dumps(record,indent=2).encode())
    print("encoded", job["dataset"],job["case"],job["modality"],len(stream),len(jpeg),flush=True)


def verify(job):
    directory = slot(job)
    record = json.loads((directory/"encoded.json").read_bytes())
    if any(record[key] != value for key,value in job.items()):
        raise ValueError("Input manifest changed after encoding")
    canonical,native = load(job)
    start = perf_counter()
    for name in ("codec","jpegxl"):
        stream = (directory/f"{name}.stream").read_bytes()
        if checksum(stream) != record[f"{name}_sha256"] or len(stream) != record[f"{name}_bytes"]:
            raise ValueError(f"Invalid {name} stream evidence")
        if name == "codec":
            magic,fmt = TYPE.unpack_from(stream)
            if magic != b"MRICT001" or fmt not in (0,1):
                raise ValueError("Invalid MRI word wrapper")
            restored = from_codec(ct_lattice.decode(stream[TYPE.size:]),"<u2" if fmt else "<i2")
        else:
            restored = jxl_decode(stream,canonical.dtype.str)
        if (restored.dtype != canonical.dtype or restored.shape != canonical.shape or checksum(restored) != job["source_sha256"]
                or restored.astype(native.dtype,copy=False).tobytes() != native.tobytes()):
            raise ValueError(f"Non-exact {name} decode for {job['case']}/{job['modality']}")
    record.update(exact=True, paired_verify_seconds=perf_counter()-start)
    save(directory/"proof.json",json.dumps(record,indent=2).encode())
    print("verified",job["dataset"],job["case"],job["modality"],flush=True)


def run(jobs,workers):
    for fn in (encode,verify):
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for task in as_completed([pool.submit(fn,job) for job in jobs]):
                task.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--dataset",choices=DATASETS)
    parser.add_argument("--plan",action="store_true")
    args = parser.parse_args()
    jobs = plan()
    if args.plan:
        for job in jobs:
            a,b = load(job)
            print(job["dataset"],job["case"],job["modality"],b.dtype,a.shape,a.min(),a.max())
    else:
        run([j for j in jobs if args.dataset in (None,j["dataset"])],args.workers)
