from concurrent.futures import ProcessPoolExecutor,as_completed
from volume_codec import *

def run_one(task):
    scan,label,cfg=task
    net=Network('cpu')
    src=np.load(pilot.CACHE/f'{scan:08d}.npy')
    data=encode(src,net,cfg)
    (WORK/f'{label}-{scan}.stream').write_bytes(data)
    row=dict(scan=scan,label=label,cfg=cfg,bytes=len(data),bpv=8*len(data)/src.size)
    print(label,scan,round(row['bpv'],6),flush=True)
    return row

if __name__=='__main__':
    ids=pilot.read_json(PREV/'protocol.json')['selection_cases']
    configs={label:dict(configuration(1),native=True,raster=True,radius=radius,local_scale=scale)
             for label,radius,scale in [('ar',1,0),('ar-wide',2,0),('ar-scale',2,2)]}
    with ProcessPoolExecutor(5,initializer=pilot.initialize) as pool:
        rows=[f.result() for f in as_completed([pool.submit(run_one,(s,name,cfg)) for name,cfg in configs.items() for s in ids])]
    pilot.save_json(HERE/'validation-ar.json',rows)
