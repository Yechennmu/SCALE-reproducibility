"""Repeat the original 16-bit per-slice JPEG XL comparator on the frozen cohort."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from bench_ct_lattice import ROOT, atomic, load_source, plan
import numpy as np

BASELINE=ROOT.parents[2]/"2026-11-25/trabit/outputs/trabit-masklink/evaluate.py"


def check(job):
    spec=spec_from_file_location("paired_jxl",BASELINE)
    comparator=module_from_spec(spec)
    spec.loader.exec_module(comparator)
    source=load_source(job)
    data=comparator.jpegxl_encode(source)
    restored=comparator.jpegxl_decode(data)
    if (len(data)!=job["jpegxl_bytes"] or restored.dtype!=source.dtype
            or restored.shape!=source.shape or not np.array_equal(restored,source)):
        raise ValueError(f"JPEG XL baseline differs for {job['case']}")
    return {"case":job["case"],"bytes":len(data),"sha256":sha256(data).hexdigest(),"exact":True}


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[task.result() for task in as_completed([pool.submit(check,j) for j in plan("test")])]
    atomic(ROOT/"ct-lattice-scale/jpegxl-proof.json",json.dumps(sorted(rows,key=lambda r:r["case"]),indent=2).encode())
    print("JPEG XL exact and matching original sizes:",len(rows),sum(r["bytes"] for r in rows))
