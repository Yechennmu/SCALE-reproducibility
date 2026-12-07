import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import ct_lattice as codec
import nibabel as nb
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent.parent/"yo"
ARCHIVE=Path.home()/"Downloads/archive.zip"
FORMAL=ROOT.parent/"outputs/mosmeddata-raster/volumes.csv"
DEV=OLD/"work/masklink-entropy/development"


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def plan(split):
    if split=="test":
        with FORMAL.open(encoding="utf-8-sig") as file:
            return [dict(case=r["case"],member="CT-3/"+r["case"]+".nii",
                         source_sha256=r["source_sha256"],jpegxl_bytes=int(r["jpegxl_bytes"]),
                         previous_bytes=int(r["raster_bytes"])) for r in csv.DictReader(file)]
    jpeg=json.loads((OLD/"outputs/masklink-a6-diagnostics/jpegxl-and-spatial.json").read_text())["jpegxl"]
    rows=[]
    for case in ("study_1033","study_1063"):
        member="CT-2/"+case+".nii"
        cap=DEV/("ct-"+case)
        meta=json.loads((cap/"capture.json").read_text())
        assert jpeg[member]["exact"]
        rows.append(dict(case=case,member=member,source_sha256=meta["voxel_sha256"],
                         jpegxl_bytes=jpeg[member]["bytes"],previous_bytes=(cap/"E1.stream").stat().st_size))
    return rows


def load_source(job):
    with ZipFile(ARCHIVE) as archive:
        image=nb.Nifti1Image.from_bytes(archive.read(job["member"]))
    source=np.ascontiguousarray(image.dataobj.get_unscaled().T)
    if source.dtype.str!="<i2" or sha256(source).hexdigest()!=job["source_sha256"]:
        raise ValueError(f"Input differs for {job['case']}")
    return source


def operation(job,action,directory):
    source=load_source(job)
    path=directory/job["case"]
    stream=path/"volume.stream"
    start=perf_counter()
    if action=="encode":
        data,parts=codec.encode(source)
        row={**job,"voxels":int(source.size),"shape":list(source.shape),"bytes":len(data),
             "parts":parts,"stream_sha256":sha256(data).hexdigest(),"encode_seconds":perf_counter()-start}
        atomic(stream,data)
        atomic(path/"encoded.json",json.dumps(row,indent=2).encode())
    else:
        row=json.loads((path/"encoded.json").read_text())
        data=stream.read_bytes()
        if sha256(data).hexdigest()!=row["stream_sha256"]:
            raise ValueError("Stream digest changed")
        restored=codec.decode(data)
        if restored.dtype!=source.dtype or restored.shape!=source.shape or not np.array_equal(restored,source):
            raise ValueError(f"Non-exact decode for {job['case']}")
        row.update(exact=True,decode_seconds=perf_counter()-start)
        atomic(path/"proof.json",json.dumps(row,indent=2).encode())
    print(action,job["case"],row["bytes"],row["jpegxl_bytes"],round(100*(1-row["bytes"]/row["jpegxl_bytes"]),3),flush=True)
    return row


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=["dev","test"])
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--run",default="ct-lattice")
    args=parser.parse_args()
    cases=plan(args.split)
    directory=ROOT/args.run/args.split
    for action in ("encode","verify"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks=[pool.submit(operation,j,action,directory) for j in cases]
            for task in as_completed(tasks):
                task.result()
