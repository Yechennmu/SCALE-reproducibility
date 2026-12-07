"""Freeze validation-only selections, then encode and verify both configurations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from tuned_codec import HERE, WORK, pilot, np, extract, encode_layers, decode, verified_model

def digestfile(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze():
    rankings = {}
    searches = ['validation-search.json','validation-groups.json','validation-finalists.json',
                'validation-neighborhood.json']
    extra = HERE/'validation-neighborhood-refine.json'
    if extra.exists():
        searches.append(extra.name)
    for name in searches:
        for r in pilot.read_json(HERE/name)['ranked']:
            key='extended' if r['config'].get('extension') else 'original_neighborhood'
            if key not in rankings or rankings[key]['bpv']>r['bpv']:
                rankings[key]=dict(**r,search=name)
    split_path=pilot.CACHE/'split.json'
    split=pilot.read_json(split_path)
    selection=pilot.read_json(pilot.HERE/'protocol.json')['cases']
    old_report=pilot.read_json(pilot.HERE/'official-results.json')
    test=split['test']
    if len(test)!=30 or set(test)&set(split['validation']+split['train']) or set(selection)-set(split['validation']):
        raise ValueError('Invalid split')
    if set(test)!={r['scan_id'] for r in old_report['cases']}:
        raise ValueError('Unpaired previous test')
    locked=dict(target=1.9,selection_cases=selection,official=test,protected_validation=sorted(set(split['validation'])-set(selection)),
                selection=rankings,inputs={x:digestfile(HERE/x) for x in
                ['prediction.py','tuned_codec.py','range_tuned.py','range.dll',*searches]},
                split_sha256=digestfile(split_path),baseline_sha256=digestfile(pilot.HERE/'official-results.json'),
                profile_sha256=digestfile(pilot.TRAINED/'selected-profile.json'),jobs=6)
    path=HERE/'protocol.json'
    if path.exists() and pilot.read_json(path)!=locked:
        raise ValueError('Frozen configuration differs')
    pilot.save_json(path,locked)
    return locked


def verify(directory,checkpoint):
    pilot.initialize()
    out={}
    for name in ['original_neighborhood','extended']:
        data=(directory/(name+'.stream')).read_bytes()
        start=perf_counter()
        restored=decode(data,checkpoint)
        out[name]=dict(shape=list(restored.shape),dtype=restored.dtype.str,voxels_sha256=pilot.digest(restored),
                       stream_sha256=pilot.digest(data),bytes=len(data),decode_seconds=perf_counter()-start)
    print(json.dumps(out))


def job(task):
    scan,expected,partition,protocol_hash,selection=task
    directory=WORK/partition/str(scan)
    directory.mkdir(parents=True,exist_ok=True)
    result=directory/'result.json'
    if result.exists():
        r=pilot.read_json(result)
        if (r['protocol']==protocol_hash and r['source_sha256']==expected and all(
                digestfile(directory/(name+'.stream'))==m['stream_sha256'] for name,m in r['methods'].items())):
            return r
    src=np.load(pilot.CACHE/f'{scan:08d}.npy',allow_pickle=False)
    if pilot.digest(src)!=expected:
        raise ValueError(f'Source checksum differs for {scan}')
    profile=pilot.read_json(pilot.TRAINED/'selected-profile.json')
    checkpoint=pilot.TRAINED/profile['checkpoint']
    model=verified_model(checkpoint,profile['checkpoint_sha256'])
    start=perf_counter()
    mode=selection['extended']['config']['extension']
    layers=extract(src,model,profile,extended='deep' if mode in ('deep','aligned','history') else True)
    extraction=perf_counter()-start
    times={}
    for name,record in selection.items():
        start=perf_counter()
        data=encode_layers(src,layers,profile,record['config'])
        (directory/(name+'.stream')).write_bytes(data)
        times[name]=perf_counter()-start
    del layers, model
    child=subprocess.run([sys.executable,'-B',str(Path(__file__)),'verify',str(directory),str(checkpoint)],
                         capture_output=True,text=True)
    if child.returncode:
        raise RuntimeError(child.stderr)
    proof=json.loads(child.stdout.strip().splitlines()[-1])
    for name,m in proof.items():
        if (m['shape']!=list(src.shape) or m['dtype']!=src.dtype.str or m['voxels_sha256']!=expected or
                m['stream_sha256']!=digestfile(directory/(name+'.stream'))):
            raise ValueError(f'Independent reconstruction differs for {scan}/{name}')
        m.update(exact=True,bpv=m['bytes']*8/src.size,pack_and_fit_seconds=times[name])
    r=dict(scan_id=scan,source_sha256=expected,voxels=src.size,protocol=protocol_hash,methods=proof,
           shared_feature_seconds=extraction)
    pilot.save_json(result,r)
    print(partition,scan,{n:round(m['bpv'],5) for n,m in proof.items()},flush=True)
    return r


def run():
    protocol=freeze()
    profile=pilot.read_json(pilot.TRAINED/'selected-profile.json')
    protocol_hash=digestfile(HERE/'protocol.json')
    for partition,manifest_name in [('protected_validation','train-data.json'),('official','test-data.json')]:
        ids=protocol[partition]
        manifest=pilot.read_json(pilot.CACHE/manifest_name)
        tasks=[(scan,manifest[str(scan)]['voxels_zyx_sha256'],partition,protocol_hash,protocol['selection']) for scan in ids]
        with ProcessPoolExecutor(protocol['jobs'],initializer=pilot.initialize) as pool:
            rows=[f.result() for f in as_completed([pool.submit(job,t) for t in tasks])]
        rows.sort(key=lambda r:r['scan_id'])
        voxels=sum(r['voxels'] for r in rows)
        charges=(pilot.TRAINED/profile['checkpoint']).stat().st_size+(HERE/'range.dll').stat().st_size
        summary={}
        for name in protocol['selection']:
            values=[r['methods'][name] for r in rows]
            total=sum(m['bytes'] for m in values)
            summary[name]=dict(bytes=total,bpv=total*8/voxels,with_resources_bpv=(total+charges)*8/voxels,
                               below_190=sum(m['bpv']<=1.90 for m in values),cases=len(rows),exact=sum(m['exact'] for m in values))
        if partition=='official':
            old={r['scan_id']:r for r in pilot.read_json(pilot.HERE/'official-results.json')['cases']}
            for name in summary:
                deltas=[]
                for r in rows:
                    prior=old[r['scan_id']]
                    if prior['source_sha256']!=r['source_sha256']:
                        raise ValueError('Input no longer matches baseline')
                    deltas.append(prior['methods']['masklink']['bytes']-r['methods'][name]['bytes'])
                summary[name].update(saved_bytes=sum(deltas),smaller=sum(d>0 for d in deltas))
        pilot.save_json(HERE/(partition+'-results.json'),dict(protocol_sha256=protocol_hash,partition=partition,
                        voxels=voxels,shared_bytes=charges,summary=summary,cases=rows))
        print(partition,summary,flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='verify':
        verify(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        run()
