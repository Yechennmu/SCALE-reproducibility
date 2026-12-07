"""Audit and load unscaled DICOM CT voxel arrays from the CHAOS release."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pydicom

ROOT = Path(__file__).resolve().parent.parent
ARCHIVES = {split: ROOT / "outputs" / f"CHAOS_{split.title()}_Sets.zip" for split in ("train", "test")}
OUTPUT = ROOT / "outputs" / "chaos-ct-a6"


def jobs(archive, split):
    cases = defaultdict(list)
    for entry in archive.infolist():
        parts = entry.filename.split("/")
        if len(parts) == 5 and parts[:2] == [f"{split.title()}_Sets", "CT"] and parts[3] == "DICOM_anon" and parts[4].endswith(".dcm"):
            cases[int(parts[2])].append((entry.filename, f"{entry.CRC:08x}"))
    expected = 2874 if split == "train" else 3533
    if len(cases) != 20 or sum(map(len, cases.values())) != expected:
        raise ValueError(f"Unexpected CT partition {split}")
    return [
        {"case": case, "member": f"{split}/CT/{case}", "slices": sorted(cases[case])}
        for case in sorted(cases)
    ]


def load(archive, job):
    arrays = {}
    series = set()
    geometry = {}
    for member, crc in job["slices"]:
        if f"{archive.getinfo(member).CRC:08x}" != crc:
            raise ValueError(f"Archive entry changed: {member}")
        ds = pydicom.dcmread(BytesIO(archive.read(member)))
        index = int(ds.InstanceNumber)
        if (index in arrays or ds.Modality != "CT" or
                (ds.Rows, ds.Columns, ds.BitsAllocated, ds.BitsStored) != (512, 512, 16, 16)):
            raise ValueError(f"Unexpected CT slice layout: {member}")
        pixels = ds.pixel_array
        dtype = "<i2" if ds.PixelRepresentation == 1 else "<u2"
        array = np.ascontiguousarray(pixels, dtype=dtype)
        if array.shape != (512, 512):
            raise ValueError(f"Unexpected CT image dimensions: {member}")
        arrays[index] = array
        series.add(str(ds.SeriesInstanceUID))
        normal = np.cross(*np.asarray(ds.ImageOrientationPatient, dtype=float).reshape(2, 3))
        geometry[index] = float(np.dot(normal, np.asarray(ds.ImagePositionPatient, dtype=float)))
    order = sorted(arrays)
    positions = np.diff([geometry[index] for index in order])
    if (len(series) != 1 or len({a.dtype.str for a in arrays.values()}) != 1
            or order != list(range(1, len(order) + 1))
            or not (np.all(positions > 0) or np.all(positions < 0))):
        raise ValueError(f"Unexpected CT series geometry for {job['member']}")
    return np.stack([arrays[index] for index in order])
