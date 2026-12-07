from concurrent.futures import ProcessPoolExecutor,as_completed
from volume_codec import *

def choice(label):
    cfg=dict(configuration(1),native=True,raster=True,radius=1,local_scale=0,scale_bins=2.4,block_guard=True)
    if label.startswith('phase'):
        weights='calibrator-final.pt' if label!='phase' else 'calibrator-phase.pt'
        if label=='phase-fine': cfg.update(quant_step=4,scale_bins=3.2,fit_stride=1,edges=[600,950,1250])
    else:
        weights='calibrator-slice.pt'
        cfg.update(slice_order=True,spacing=2 if label.endswith('2') else 1,subphases=1 if label.startswith('unsplit') else 2)
    cfg.update(calibrator=weights,calibrator_sha256=pilot.digest((HERE/weights).read_bytes()))
    return cfg

def task(arg):
    label,scan=arg
    src=np.load(pilot.CACHE/f'{scan:08d}.npy')
    cfg=choice(label)
    net=Network('cuda')
    stream=encode(src,net,cfg)
    (WORK/f'{label}-{scan}.stream').write_bytes(stream)
    row=dict(label=label,scan=scan,config=cfg,bytes=len(stream),voxels=src.size,bpv=8*len(stream)/src.size)
    pilot.save_json(WORK/f'{label}-{scan}.json',row)
    print(label,scan,round(row['bpv'],6),flush=True)
    return row

if __name__=='__main__':
    scans=pilot.read_json(PREV/'protocol.json')['selection_cases']
    tasks=[(label,s) for label in sys.argv[1:] for s in scans]
    with ProcessPoolExecutor(3,initializer=pilot.initialize) as pool:
        rows=list(pool.map(task,tasks))
    pilot.save_json(HERE/('validation-'+'-'.join(sys.argv[1:])+'.json'),rows)
