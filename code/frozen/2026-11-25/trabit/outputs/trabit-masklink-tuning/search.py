"""Rank only validation volumes by complete stream bytes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import pickle
from tuned_codec import HERE, WORK, pilot, np, encode_layers

edges = list(range(320,1793,128))
robust = dict(edges=edges, floor=16, spread=.12, iterations=3, huber=2, ridge=4)
base = dict(edges=[16,128], floor=12, spread=.25, iterations=1,huber=2,ridge=8)
ent = dict(history=511,strength=64,mag_step=8,scale_weight=0,activity_bins=4,smooth=3)

def configurations():
    yield 'control',base
    yield 'three',dict(base,edges=[700,1150])
    yield 'groups',dict(base,edges=edges)
    yield 'fit',robust
    yield 'entropy',dict(base,entropy=ent)
    for name, over in [('combined',{}),('more-history',dict(history=2047,strength=64)),
                       ('short-history',dict(history=127,strength=32)),
                       ('activity8',dict(activity_bins=8,smooth=2,history=1023)),
                       ('wide-mag',dict(mag_step=16,scale_weight=1)),
                       ('activity2',dict(activity_bins=2,smooth=2,mag_step=4))]:
        yield name, dict(robust,entropy=dict(ent,**over))

def trial(job):
    label,cfg,scan = job
    mode=cfg.get('extension')
    suffix='-deep' if mode in ('deep','aligned','history') else '-ext' if mode else ''
    path=WORK/f'{scan}{suffix}.pickle'
    with path.open('rb') as f:
        layers = pickle.load(f)
    profile = pilot.read_json(pilot.TRAINED/'selected-profile.json')
    src = np.load(pilot.CACHE/f'{scan:08d}.npy',mmap_mode='r')
    packed = encode_layers(src,layers,profile,cfg)
    print(label,scan,round(len(packed)*8/src.size,6),flush=True)
    return dict(label=label,scan=scan,bytes=len(packed),voxels=src.size,config=cfg)

def search(trials, name):
    scans = pilot.read_json(pilot.HERE/'protocol.json')['cases']
    with ProcessPoolExecutor(6,initializer=pilot.initialize) as pool:
        rows=list(pool.map(trial,[(label,cfg,s) for label,cfg in trials for s in scans]))
    ranked=[]
    for label,cfg in trials:
        subset=[r for r in rows if r['label']==label]
        ranked.append(dict(label=label,config=cfg,bpv=8*sum(r['bytes'] for r in subset)/sum(r['voxels'] for r in subset)))
    ranked.sort(key=lambda r:r['bpv'])
    pilot.save_json(HERE/name,dict(cases=scans,ranked=ranked,records=rows))
    print([(r['label'],round(r['bpv'],6)) for r in ranked],flush=True)

if __name__=='__main__':
    search(list(configurations()),'validation-search.json')
