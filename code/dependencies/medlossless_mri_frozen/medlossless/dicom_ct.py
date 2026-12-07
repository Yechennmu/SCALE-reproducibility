"""Read and audit classic single-frame CT series as stored integer pixels."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from pydicom import dcmread
from pydicom.errors import InvalidDicomError
from pydicom.pixels import pixel_array
from pydicom.uid import (
    CTImageStorage, DeflatedExplicitVRLittleEndian, ExplicitVRBigEndian,
    ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEG2000Lossless,
    JPEGLossless, JPEGLosslessSV1, JPEGLSLossless, RLELossless,
)


_TAGS = [
    "SOPClassUID", "SOPInstanceUID", "SeriesInstanceUID", "StudyInstanceUID",
    "FrameOfReferenceUID", "ImageType", "AnatomicalOrientationType", "NumberOfFrames",
    "SamplesPerPixel", "PhotometricInterpretation", "Rows", "Columns", "BitsAllocated",
    "BitsStored", "HighBit", "PixelRepresentation", "Manufacturer", "PixelSpacing", "ImagePositionPatient",
    "ImageOrientationPatient", "RescaleSlope", "RescaleIntercept", "RescaleType",
]
_TRANSFER_SYNTAXES = {
    ExplicitVRLittleEndian, ImplicitVRLittleEndian, ExplicitVRBigEndian,
    DeflatedExplicitVRLittleEndian, RLELossless, JPEGLSLossless,
    JPEG2000Lossless, JPEGLossless, JPEGLosslessSV1,
}


def _ds_text(value):
    return str(getattr(value, "original_string", value))


def _geometry(header):
    geometry = {}
    for field, tag, count in (
        ("image_position_patient", "ImagePositionPatient", 3),
        ("image_orientation_patient", "ImageOrientationPatient", 6),
        ("pixel_spacing", "PixelSpacing", 2),
    ):
        geometry[field] = [_ds_text(value) for value in header[tag].value]
        if len(geometry[field]) != count or not np.isfinite(np.array(geometry[field], np.float64)).all():
            raise ValueError(f"invalid {tag}")
    for field, tag in (("rescale_slope", "RescaleSlope"), ("rescale_intercept", "RescaleIntercept")):
        geometry[field] = _ds_text(header[tag].value)
        if not np.isfinite(float(geometry[field])):
            raise ValueError(f"invalid {tag}")
    if float(geometry["rescale_slope"]) == 0:
        raise ValueError("zero RescaleSlope")
    if "RescaleType" in header:
        geometry["rescale_type"] = str(header.RescaleType)
    return geometry


def _format(header):
    bits = int(header.BitsStored)
    signed = int(header.PixelRepresentation)
    photometric = str(header.PhotometricInterpretation)
    shape = (int(header.Rows), int(header.Columns))
    if (int(header.get("NumberOfFrames", 1)) != 1 or int(header.SamplesPerPixel) != 1
            or photometric != "MONOCHROME2"):
        raise ValueError("expected single-frame MONOCHROME2 CT")
    if int(header.BitsAllocated) != 16 or not 1 <= bits <= 16 or int(header.HighBit) != bits - 1:
        raise ValueError("unsupported BitsAllocated, BitsStored or HighBit")
    if signed not in (0, 1) or min(shape) < 1:
        raise ValueError("invalid PixelRepresentation or dimensions")
    if header.file_meta.TransferSyntaxUID not in _TRANSFER_SYNTAXES:
        raise ValueError(f"unsupported transfer syntax {header.file_meta.TransferSyntaxUID}")
    if header.get("AnatomicalOrientationType", "BIPED") != "BIPED":
        raise ValueError("unsupported anatomical orientation type")
    return shape, bits, signed


def _pixel_fields(header):
    return {
        "PixelRepresentation": int(header.PixelRepresentation),
        "BitsAllocated": int(header.BitsAllocated),
        "BitsStored": int(header.BitsStored),
        "Rows": int(header.Rows),
        "Columns": int(header.Columns),
        "PhotometricInterpretation": str(header.PhotometricInterpretation),
    }


def _prepare_series(items):
    reference = items[0][1]
    image_format = _format(reference)
    reference_fields = _pixel_fields(reference)
    frame = reference.FrameOfReferenceUID
    study = reference.StudyInstanceUID
    reference_geometry = _geometry(reference)
    directions = np.array(reference_geometry["image_orientation_patient"], np.float64).reshape(2, 3)
    if not np.allclose(directions @ directions.T, np.eye(2), rtol=0, atol=1e-4):
        raise ValueError("ImageOrientationPatient directions are not orthonormal")
    normal = np.cross(*directions)
    normal /= np.linalg.norm(normal)
    if abs(normal[2]) < 0.9:
        raise ValueError("series is outside the axial orientation tolerance")
    spacing = np.array(reference_geometry["pixel_spacing"], np.float64)
    if np.any(spacing <= 0):
        raise ValueError("nonpositive PixelSpacing")
    instances = set()
    slices = []
    for path, header in items:
        current_fields = _pixel_fields(header)
        mismatches = [
            f"{field}={reference_fields[field]}->{current_fields[field]}"
            for field in reference_fields
            if current_fields[field] != reference_fields[field]
        ]
        if mismatches:
            raise ValueError("inconsistent fields: " + ", ".join(mismatches))
        if _format(header) != image_format or header.FrameOfReferenceUID != frame or header.StudyInstanceUID != study:
            raise ValueError("inconsistent study or frame of reference")
        instance = header.SOPInstanceUID
        if instance in instances:
            raise ValueError("duplicate SOPInstanceUID")
        instances.add(instance)
        geometry = _geometry(header)
        orientation = np.array(geometry["image_orientation_patient"], np.float64)
        if not np.allclose(orientation, directions.reshape(-1), rtol=0, atol=1e-4):
            raise ValueError("inconsistent ImageOrientationPatient")
        actual_spacing = np.array(geometry["pixel_spacing"], np.float64)
        if np.any(actual_spacing <= 0) or not np.allclose(actual_spacing, spacing, rtol=0, atol=1e-4):
            raise ValueError("inconsistent PixelSpacing")
        position = np.array(geometry["image_position_patient"], np.float64)
        slices.append((float(position @ normal), path, geometry))
    slices.sort(key=lambda item: item[0])
    offsets = np.array([projection for projection, _, _ in slices], np.float64)
    gaps = np.diff(offsets)
    if not np.isfinite(offsets).all() or np.any(gaps <= 1e-3):
        raise ValueError("duplicate or invalid projected slice position")
    metadata = dict(reference_fields)
    metadata["manufacturer"] = str(reference.get("Manufacturer", ""))
    return image_format, slices, gaps, metadata


def _decode_series(image_format, slices):
    shape, bits, signed = image_format
    dtype = np.dtype("<i2" if signed else "<u2")
    offset = 1 << (bits - 1) if signed else 0
    volume = np.empty((len(slices), *shape), dtype=dtype)
    for index, (_, path, _) in enumerate(slices):
        try:
            pixels = pixel_array(path, raw=True)
        except (AttributeError, InvalidDicomError, NotImplementedError, OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"slice {index} pixel decode failed ({type(exc).__name__}): {exc}") from exc
        if pixels.shape != shape or pixels.dtype.kind != dtype.kind or pixels.dtype.itemsize != dtype.itemsize:
            raise ValueError(f"slice {index} decoded shape or dtype differs from CT header")
        if int(pixels.min()) < -offset or int(pixels.max()) >= (1 << bits) - offset:
            raise ValueError(f"slice {index} has values outside BitsStored")
        volume[index] = pixels
    return volume


def read_ct(directory, series_uid=None):
    """Audit a DICOM directory and return (selected volume, CT geometry, audit)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("CT input must be a directory")
    groups = {}
    counts = {"files": 0, "unrecognized": 0, "other_sop_class": 0, "localizers": 0, "missing_series_uid": 0}
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        counts["files"] += 1
        try:
            header = dcmread(path, stop_before_pixels=True, specific_tags=_TAGS)
        except InvalidDicomError:
            counts["unrecognized"] += 1
            continue
        if header.get("SOPClassUID") != CTImageStorage:
            counts["other_sop_class"] += 1
            continue
        image_type = header.get("ImageType", [])
        if "LOCALIZER" in image_type:
            counts["localizers"] += 1
            continue
        uid = str(header.get("SeriesInstanceUID", ""))
        if not uid:
            counts["missing_series_uid"] += 1
            continue
        if series_uid is None or uid == series_uid:
            groups.setdefault(uid, []).append((path, header))

    audit = {"scan_counts": counts, "selected_series": None, "series": []}
    candidates = []
    for uid, items in sorted(groups.items()):
        series_key = sha256(uid.encode("utf-8")).hexdigest()
        entry = {"series_key": series_key, "slices": len(items)}
        audit["series"].append(entry)
        try:
            image_format, slices, gaps, metadata = _prepare_series(items)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            entry.update(status="rejected", reason=str(exc))
            continue
        coverage = slices[-1][0] - slices[0][0]
        entry.update(coverage_mm=coverage, gaps_mm=gaps.tolist(), bits_stored=image_format[1], **metadata)
        candidates.append((-coverage, uid, image_format, slices, entry))

    selected = geometry = None
    for _, _, image_format, slices, entry in sorted(candidates, key=lambda item: item[:2]):
        try:
            pixels = _decode_series(image_format, slices)
        except ValueError as exc:
            entry.update(status="rejected", reason=str(exc))
            continue
        entry.update(status="accepted", shape=list(pixels.shape), dtype=pixels.dtype.str,
                     pixel_range=[int(pixels.min()), int(pixels.max())],
                     pixel_sha256=sha256(pixels.tobytes()).hexdigest())
        if selected is None:
            selected = pixels
            geometry = {"photometric_interpretation": "MONOCHROME2", "slices": [item[2] for item in slices]}
            audit["selected_series"] = entry["series_key"]
    return selected, geometry, audit
