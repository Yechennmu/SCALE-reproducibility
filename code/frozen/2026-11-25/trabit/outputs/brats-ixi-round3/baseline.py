from data import *
from adapter import vc,float_extra,restore
from eval_case import panel
import struct
from concurrent.futures import ProcessPoolExecutor
def baseline(item):
    ds,case,mode=item
    f=WORK/'jpegxl'/ds/case/(mode+'.json')
    if f.exists():return read(f)
    a=load_volume(*item);q=proxy(a);sha=digest(a)
    if ds=='ixi':
        evidence=IXI/'baseline_rows/JPEGXL'/mode/(case+'.json')
        row=read(evidence);stream=Path(row['stream'])
        if (row['exact'] and row['source_sha256']==sha and row['voxels']==a.size
                and stream.exists() and digest(stream.read_bytes())==row['stream_sha256']):
            result=dict(bytes=row['bytes'],source_sha=sha,voxels=a.size,exact=True,method='prior verified JPEG XL',
                        path=str(stream),stream_sha=row['stream_sha256'])
            save(f,result);return result
    encoded=vc.pilot.jpegxl_encode(q)
    extra=float_extra(a,q)
    if a.dtype.str=='<f4':encoded=b'JXLF32V1'+vc.pack(extra)+encoded
    stream=f.with_suffix('.jxlpack')
    f.parent.mkdir(parents=True,exist_ok=True)
    stream.write_bytes(encoded)
    physical=stream.read_bytes()
    if a.dtype.str=='<f4':
        r=vc.Reader(physical[8:]);extra=r.packet();physical=bytes(r.b[r.at:])
    recon=restore(vc.pilot.jpegxl_decode(physical),a.dtype.str,extra)
    if recon.shape!=a.shape or recon.dtype!=a.dtype or digest(recon)!=sha:raise ValueError('JPEG XL mismatch')
    result=dict(bytes=len(encoded),source_sha=sha,voxels=a.size,exact=True,path=str(stream),stream_sha=digest(encoded),method='verified JPEG XL')
    save(f,result);return result
def run_baselines(items):
    with ProcessPoolExecutor(3) as pool:return list(pool.map(baseline,items))
if __name__=='__main__':
    run_baselines([(ds,c,m) for ds in MODES for c in panel(ds) for m in MODES[ds]])
