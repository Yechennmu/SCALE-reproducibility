"""Fixed two remaining Coronal cases from the existing six-case training-domain panel."""
import sys
from zipfile import ZipFile
from mrnet_uint8 import encode as old_encode, decode as old_decode
from mrnet_lattice import encode, decode, SCRATCH, OUT, a6, np, hash_array, codec
from evaluate_external import ARCHIVES, load_volume, jpegxl, jpegxl_decode


def run():
    a6.impl.vc.pilot.initialize()
    plan=a6.read(OUT.parent/"masklink-entropy/stability/manifest.json")
    locked=[j for j in plan["cases"] if j["dataset"]=="mrnet"][4:]
    if [j["case"] for j in locked]!=["0481","0116"]:
        raise ValueError("Frozen training panel differs")
    action=sys.argv[1]
    for job in locked:
        case=job["case"]
        with ZipFile(ARCHIVES["mrnet"]) as archive:
            src,_=load_volume(archive,job)
        old=SCRATCH/f"{case}-previous.stream"
        jxl=SCRATCH/f"{case}-jpegxl.stream"
        if action=="controls":
            a6.atomic_data(old,old_encode(src,0))
            jpegxl(src,save_path=jxl)
            print("paired controls",case,flush=True)
            continue
        mode=a6.read(OUT/"selection.json")["selected"]
        new=SCRATCH/f"{case}-{mode}.stream"
        if action=="encode":
            a6.atomic_data(new,encode(src,mode))
            print("encoded",case,mode,new.stat().st_size,flush=True)
            continue
        if action!="verify": raise ValueError(action)
        for tag,path,decoder in [("previous",old,old_decode),("jpegxl",jxl,jpegxl_decode),(mode,new,decode)]:
            stream=path.read_bytes()
            rec=decoder(stream)
            if src.dtype!=rec.dtype or not np.array_equal(src,rec): raise ValueError(f"{case} {tag}")
            a6.write(OUT/f"{case}-{tag}.json",dict(case=case,order=tag,bytes=len(stream),
                     shape=list(src.shape),voxels=src.size,bpv=len(stream)*8/src.size,
                     voxel_sha256=hash_array(rec),stream_sha256=codec.sha_bytes(stream),exact=True))
        print("verified all three",case,flush=True)


if __name__=="__main__": run()
