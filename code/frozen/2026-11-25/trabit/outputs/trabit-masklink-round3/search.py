from concurrent.futures import ProcessPoolExecutor,as_completed
from volume_codec import *

def run_one(task):
    scan,spacing=task
    net=Network('cpu')
    src=np.load(pilot.CACHE/f'{scan:08d}.npy')
    data=encode(src,net,configuration(spacing))
    (WORK/f'validation-{scan}-{spacing}.stream').write_bytes(data)
    row=dict(scan=scan,spacing=spacing,bytes=len(data),bpv=8*len(data)/src.size)
    print(row,flush=True)
    return row

if __name__=='__main__':
    ids=pilot.read_json(PREV/'protocol.json')['selection_cases']
    with ProcessPoolExecutor(6,initializer=pilot.initialize) as pool:
        rows=[f.result() for f in as_completed([pool.submit(run_one,(s,k)) for k in (1,2,4) for s in ids])]
    pilot.save_json(HERE/'validation.json',rows)
