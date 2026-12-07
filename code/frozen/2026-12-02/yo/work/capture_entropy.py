"""Capture the native E0 frame inputs from exact whole-volume decodes."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import os
import sys
from zipfile import ZipFile

from evaluate_external import ARCHIVES, RELEASE_ROOT, a6, hash_array, load_volume, np
from run_diagnostics import profile, SCRATCH as DIAGNOSTIC_STREAMS
from prepare_diagnostics import OUT as DIAGNOSTICS
import diagnostic_codec as codec

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "masklink-entropy"
STATE = HERE / "masklink-entropy"


def lock():
    dev = a6.read(DIAGNOSTICS / "protocol.json")["datasets"]
    fit = []
    validation = []
    for domain, arm in (("mrnet", "M0"), ("ct", "C2")):
        flt = lambda j: domain == "ct" or j["group"] == "coronal"
        jobs = [job for job in dev[domain]["fit"] if flt(job)]
        selected = min(jobs, key=lambda j: sha256(f"entropy-calibration:42:{j['member']}".encode()).digest())
        fit.append({**selected, "arm": arm, "split": "calibration"})
        validation.extend({**job, "arm": arm, "split": "development"}
                          for job in dev[domain]["development"] if flt(job))
    assert not {j["member"] for j in fit} & {j["member"] for j in validation}
    manifest = {"frozen_diagnostic_protocol_sha256":a6.digest(DIAGNOSTICS / "protocol.json"),
                "development": validation, "calibration": fit,
                "scope":"Four predictor-held-out development cases and two disjoint training calibration cases. MRNet Coronal only.",
                "trabit_reference":"Frozen pilot cohort, audit only."}
    path = OUT / "protocol.json"
    if path.exists():
        if a6.read(path) != manifest:
            raise ValueError("Locked entropy cohort differs")
    else:
        a6.write(path, manifest, immutable=True)
    return manifest


class Recorder:
    def __init__(self, state, file):
        self.state = state
        self.file = file
        self.sizes = []

    def frame(self, signed, prediction, k, features, payload=None):
        if payload is None:
            raise ValueError("Capture requires an original range packet")
        coded = self.state.frame(signed, prediction, k, features, payload)
        delta = (coded + prediction).astype("<i2").astype("<i4") - prediction
        for column, dtype in ((delta, "<i2"), (prediction, "<i2"), (k, "u1"), (features, "u1")):
            self.file.write(np.ascontiguousarray(column, dtype=dtype).tobytes())
        self.sizes.append((len(delta), len(payload)))
        return coded


def capture(stream, preset, domain, group, directory, expected_hash, native_dtype):
    proof = directory / "capture.json"
    if proof.exists():
        old = a6.read(proof)
        if old["stream_sha256"] == sha256(stream).hexdigest() and old["voxel_sha256"] == expected_hash:
            return
        raise ValueError(f"Existing capture differs for {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    data_path = directory / "frames.bin"
    temporary = data_path.with_suffix(".part")
    original = codec.entropy_state
    with temporary.open("wb") as file:
        record = None

        @contextmanager
        def recorder(cfg, settings, measure=False):
            nonlocal record
            with original(cfg, settings, measure) as state:
                record = Recorder(state, file)
                yield record

        codec.entropy_state = recorder
        try:
            rebuilt, _ = codec.decode(stream, "cuda", {}, presets={domain:preset},
                                      expected_stream=(domain, group))
        finally:
            codec.entropy_state = original
    signature = hash_array(rebuilt.astype(native_dtype, copy=False))
    if signature != expected_hash:
        raise ValueError(f"Voxel hash mismatch for {directory}")
    os.replace(temporary, data_path)
    a6.write(proof, {"stream_sha256": sha256(stream).hexdigest(), "voxel_sha256": signature,
                    "source_shape": list(rebuilt.shape), "original_stream_bytes": len(stream),
                    "frames": record.sizes, "captured_bytes": data_path.stat().st_size})
    print("captured", directory.name, len(record.sizes), "frames", flush=True)


def run(mode):
    a6.impl.vc.pilot.initialize()
    plan = lock()
    if mode == "trabit":
        pilot = a6.read(RELEASE_ROOT / "outputs/masklink-a6/pilot-manifest.json")
        for row in pilot["volumes"]:
            if row["dataset"] == "trabit":
                case = str(row["case"])
                path = RELEASE_ROOT / "work/masklink-a6/pilot/trabit" / case / "T1.stream"
                capture(path.read_bytes(), a6.presets()["trabit"], "trabit", "T1",
                        STATE / "trabit" / case, row["sha256"], "<i2")
        return
    for job in plan[mode]:
        domain, group, arm, case = (job[k] for k in ("dataset", "group", "arm", "case"))
        preset = profile(arm)
        directory = STATE / mode / f"{domain}-{case}"
        if mode == "development":
            proof = a6.read(DIAGNOSTIC_STREAMS / arm / group / (case + ".json"))
            stream = (DIAGNOSTIC_STREAMS / arm / group / (case + ".stream")).read_bytes()
            expected = proof["source_sha256"]
            if not proof["exact"] or sha256(stream).hexdigest() != proof["decode"]["stream_sha256"]:
                raise ValueError(case)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            saved = directory / "baseline.stream"
            meta = saved.with_suffix(".json")
            if saved.exists() and meta.exists():
                stream, details = saved.read_bytes(), a6.read(meta)
                if sha256(stream).hexdigest() != details["sha256"]:
                    raise ValueError(case)
                expected = details["voxel_sha256"]
            else:
                with ZipFile(ARCHIVES[domain]) as archive:
                    source, _ = load_volume(archive, job)
                expected = hash_array(source)
                integer = source.astype("<i2", copy=False)
                support = integer != (0 if domain == "mrnet" else -2048)
                predictor = codec.Predictor(preset["config"], group, "cuda", {}, support, preset=preset)
                print("encoding calibration", case, flush=True)
                stream, _, _, _ = codec.encode(integer, predictor, group)
                a6.atomic_data(saved, stream)
                a6.write(meta, {"sha256": sha256(stream).hexdigest(), "voxel_sha256": expected})
        capture(stream, preset, domain, group, directory, expected, "u1" if domain == "mrnet" else "<i2")


if __name__ == "__main__":
    run(sys.argv[1])

