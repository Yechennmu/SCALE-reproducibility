"""Execute locked configurations and compare independent reconstructed volumes."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import groupby
from time import sleep
import traceback

from ablation_codec import *

BUNDLE = b'MLABCASE'
CONF = {
    'A0': config('trabit',m2=False,intensity=False,scale=False,adapt='off',entropy='rice'),
    'A1': config('trabit',intensity=False,scale=False,adapt='off',entropy='rice'),
    'A2': config('trabit',intensity=False,scale=False,entropy='rice'),
    'A3': config('trabit',intensity=False,scale=False),
    'A4': config('trabit'),
    'A5': config('trabit',m2=False,intensity=False,scale=False),
    'A6': config('trabit',m2=False),
    'B10': config('trabit',scale=False),
    'B01': config('trabit',intensity=False),
    'C00': config('ixi',intensity=False,scale=False,adapt='off',entropy='rice'),
    'C10': config('ixi',intensity=False,scale=False,entropy='rice'),
    'C01': config('ixi',intensity=False,scale=False,adapt='off'),
    'C11': config('ixi',intensity=False,scale=False),
    'C20': config('ixi',intensity=False,scale=False,adapt='global'),
    'C-pool': config('ixi',intensity=False,scale=False,adapt='one_group'),
    'C-final': config('ixi'),
    'C-final-noadapt': config('ixi',adapt='off'),
    'C-final-static': config('ixi',probability='static'),
    'C-final-no-update': config('ixi',probability='freeze-neutral'),
    'D0': config('brats',references=False),
    'D1': config('brats',references=False,support='union-repeat'),
    'D2': config('brats',references=False,support='shared'),
    'D3': config('brats',support='shared'),
    'D-frozen': config('brats'),
    'E3': config('trabit',intensity=False,scale=False,arm='wide'),
    **{f'F{n}':config('trabit',history=n) for n in (0,1,2,4)},
    'G0': config('ixi',intensity=False,scale=False,probability='fixed'),
    'G1': config('ixi',intensity=False,scale=False,probability='static'),
    'G2': config('ixi',intensity=False,scale=False,probability='reset'),
    'G-noscale': config('ixi',intensity=False,scale=False,probability='no-scale'),
    'G-nostructure': config('ixi',intensity=False,scale=False,probability='no-structure'),
    'G-noactivity': config('ixi',intensity=False,scale=False,probability='no-activity'),
}
ALIASES={'B00':'A3','B11':'A4','E0':'A5','E1':'A3','E2':'A4','J0':'D0','J1':'D3','G3':'C11'}
SERIES={'trabit':['T1'],**domain.MODES}
GROUPS={
    'trab-basics':('A0','A5','A1','A2','A3','B01','B10','A4'),
    'trab-calibrator-only':('A6',),
    'ixi-basic':('C00','C10','C01','C11','C-pool','C20','C-final','C-final-noadapt','C-final-static'),
    'ixi-static-match':('C-final-no-update',),
    'brats':('D0','D1','D2','D3','D-frozen'),
    'schedule':('F0','F1','F2','F4'),
    'probability':('G0','G1','G2','G-noscale','G-nostructure','G-noactivity'),
    'capacity':('E3',),
}


def load_file(ds,case,mode):
    if ds=='trabit':
        p=CACHE/f'{int(case):08d}.npy'
        return np.load(p,allow_pickle=False), p.stat().st_size
    if ds=='brats':
        path=domain.BRA/f'{case}_{mode}.nii.gz'
        size=path.stat().st_size
    else:
        size=domain.archive(mode)[1][case]['bytes']
    return domain.load_volume(ds,case,mode),size


def hashes(a):
    return dict(sha256=sha_bytes(a),dtype=a.dtype.str,shape=list(a.shape))


def path_for(scope,tag,case,n):
    return STUDY/'results'/scope/tag/(str(case)+(f'-k{n}' if n else '')+'.json')


def prepare_template():
    path=STUDY/'checkpoints/trabit-mask.packbits'
    if path.exists():
        return
    net=vc.Network('cpu')
    data=mask_pack(net.model.trabit_mask)
    path.write_bytes(data)
    if not np.array_equal(mask_unpack(data,net.model.trabit_mask.shape),net.model.trabit_mask):
        raise ValueError('Serialized template mismatch')


def asset_record(cfg,mode):
    files=assets(cfg,mode)
    if cfg['entropy']=='arithmetic':
        if cfg['probability']=='full':
            files['range_dll']=PREVIOUS/'range.dll'
        elif cfg['probability']=='freeze-neutral':
            files['range_dll']=STUDY/'checkpoints/probability_frozen_prior.dll'
        else:
            files['range_dll']=STUDY/'checkpoints/probability.dll'
    files['stencil_dll']=TRABIT/'stencil.dll'
    return {k:dict(path=str(p),sha256=digest(p),bytes=p.stat().st_size) for k,p in files.items()}


def verified_independent_prefix(scope,case,n):
    """Reuse the same physical files and proofs for independently encoded modalities."""
    full=path_for(scope,'D0',case,0)
    if not full.exists():
        return None
    row=read(full)
    modes=SERIES['brats'][:n]
    if row['config']!=CONF['D0'] or any(m not in row['exact'] for m in modes):
        return None
    for key in ('ledger','metrics','assets','coefficients','logical_payloads','caches',
                'original_bytes','expected','voxels','overlap','exact'):
        row[key]={m:row[key][m] for m in modes if m in row[key]}
    row['paths']=row['paths'][:n]
    row['streams']=row['streams'][:n]
    if not all(digest(Path(s['path']))==s['sha256'] for s in row['streams']):
        raise ValueError('Reused independent prefix stream differs')
    row.update(n=n,
               physical_bytes=sum(x['bytes'] for x in row['streams']),
               reused_verified_independent_files=True,
               encode_seconds=None,
               decode_wall_seconds=None)
    return row


def repack_joint_prefix(scope,case,n,output,mask):
    """Use equivalent support and the same reconstructed reference prefix."""
    whole=path_for(scope,'D3',case,0)
    if not whole.exists():
        return False
    prior=read(whole)
    if prior['config']!=CONF['D3']:
        return False
    asset=prior['streams'][0]
    content=Path(asset['path']).read_bytes()
    if sha_bytes(content)!=asset['sha256'] or not content.startswith(BUNDLE):
        raise ValueError('Frozen joint prefix input changed')
    reader=Reader(content[len(BUNDLE):])
    shape=bytes(reader.packet())
    shared=bytes(reader.packet())
    if not np.array_equal(mask,mask_unpack(shared,json.loads(shape))):
        return False
    members=[bytes(reader.packet()) for _ in range(n)]
    path=STUDY/'bitstreams'/scope/'D3'/f'{case}-k{n}'/'shared.stream'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(BUNDLE+PACK(shape)+PACK(shared)+b''.join(PACK(b) for b in members))
    modes=SERIES['brats'][:n]
    for key in ('ledger','metrics','assets','coefficients','logical_payloads'):
        output[key]={m:prior[key][m] for m in modes if m in prior[key]}
    output['caches']={m:dict(reused=True,origin='D3 full',dependency=asset['sha256']) for m in modes}
    output['paths']=[str(path)]
    output['joint_mask_bytes']=len(shared)
    output['encode_seconds']=None
    output['repacked_prefix']=True
    return True


def encoded_case(scope,case,tags,n,device):
    cfg0=CONF[tags[0]]
    ds=cfg0['dataset']
    modes=SERIES[ds][:n or None]
    input_seconds=perf_counter()
    raw={m:load_file(ds,case,m) for m in modes}
    originals={m:x for m,(x,_) in raw.items()}
    proxies={m:domain.proxy(x) for m,x in originals.items()}
    expected={m:hashes(x) for m,x in originals.items()}
    voxels={m:int(x.size) for m,x in originals.items()}
    input_seconds=perf_counter()-input_seconds
    shared=np.logical_or.reduce([x!=0 for x in proxies.values()]) if any(CONF[t]['support']!='independent' for t in tags) else None
    overlap={m:int(np.count_nonzero(x)) for m,x in proxies.items()}
    if shared is not None:
        overlap['union']=int(np.count_nonzero(shared))
        overlap['intersection']=int(np.count_nonzero(np.logical_and.reduce([x!=0 for x in proxies.values()])))
    output={t:dict(paths=[],ledger={},metrics={},assets={},coefficients={},encode_seconds=0.,logical_payloads={},
                   caches={},case=case,dataset=ds,tag=t,n=n,original_bytes={m:raw[m][1] for m in modes},
                   expected=expected,voxels=voxels,overlap=overlap,input_seconds=input_seconds,
                   config=CONF[t]) for t in tags}
    repacked=ds=='brats' and n and 'D3' in tags and repack_joint_prefix(scope,case,n,output['D3'],shared)
    pending_tags=[t for t in tags if not (repacked and t=='D3')]
    for mode in modes:
        # Iteration keeps at most one full feature cache per encoding worker.
        mask=proxies[mode]!=0
        single_identity=sha_bytes(mask)
        joint_identity=sha_bytes(shared) if shared is not None else None
        def feature_key(t):
            cfg=CONF[t]
            support_identity=single_identity if cfg['support']=='independent' else joint_identity
            return tuple(cfg[k] for k in ('arm','m2','intensity','scale','history','references'))+(support_identity,)
        for cache_key, family in groupby(sorted(pending_tags,key=lambda t:repr(feature_key(t))),key=feature_key):
            prepared=None
            by_fit={}
            feature_origin=None
            for tag in family:
                cfg=CONF[tag]
                out=output[tag]
                start=perf_counter()
                net=Predictor(cfg,mode,device,proxies,shared if cfg['support']!='independent' else mask)
                reused=prepared is not None
                if not reused:
                    prepared=extract(originals[mode],net)
                    feature_origin=tag
                active_observation=tag in ('A0','A1','A2','A3','A4','A5','A6','B10','B01','C01','C11','C20','C-final',
                                         'C-final-noadapt','D0','D3','E3','F0','F1','F2','F4')
                data,ledger,metrics,coef=encode(originals[mode],net,mode,prepared,by_fit.setdefault(cfg['adapt'],{}),active_observation)
                elapsed=perf_counter()-start
                out['ledger'][mode]=ledger
                out['metrics'][mode]=metrics
                out['encode_seconds']+=elapsed
                out['assets'][mode]=asset_record(cfg,mode)
                out['caches'][mode]=dict(reused=reused,origin=feature_origin,
                    dependency=sha_bytes(json.dumps([list(cache_key),net.identity,expected,overlap],sort_keys=True).encode()))
                if cfg['adapt'] in ('volume','one_group','global'):
                    out['coefficients'][mode]=coef.tolist()
                out['logical_payloads'][mode]=len(data)
                folder=STUDY/'bitstreams'/scope/tag/(str(case)+(f'-k{n}' if n else ''))
                folder.mkdir(parents=True,exist_ok=True)
                p=folder/(mode+'.stream')
                if cfg['support']=='shared':
                    p=folder/(mode+'.partstream')
                p.write_bytes(data)
                out['paths'].append(str(p))
                print('encoded',scope,tag,case,mode,len(data),flush=True)
    for tag,out in output.items():
        if CONF[tag]['support']=='shared' and not out.get('repacked_prefix'):
            mask=mask_pack(shared)
            stream=BUNDLE+PACK(json.dumps(list(shared.shape)).encode())+PACK(mask)+b''.join(
                PACK(Path(p).read_bytes()) for p in out['paths'])
            final=Path(out['paths'][0]).with_name('shared.stream')
            final.write_bytes(stream)
            for p in out['paths']:
                Path(p).unlink()
            out['paths']=[str(final)]
            out['joint_mask_bytes']=len(mask)
        out['streams']=[dict(path=p,bytes=Path(p).stat().st_size,sha256=digest(Path(p))) for p in out['paths']]
    return output


def decode_paths(paths,device,write_dir):
    refs={}
    recon=[]
    start=perf_counter()
    def decode_volume(stream,shared=None):
        hdr_reader=Reader(stream[len(MAGIC):])
        hdr_reader.packet();hdr_reader.packet()
        hdr=json.loads(bytes(Reader(unwrap_brotli(hdr_reader.b[hdr_reader.at:])).packet()))
        before=perf_counter()
        array,proxy=decode(stream,device,refs,shared)
        elapsed=perf_counter()-before
        mode=hdr['mode']
        refs[mode]=proxy
        path=write_dir/(mode+'.npy')
        np.save(path,array,allow_pickle=False)
        recon.append(dict(mode=mode,path=str(path),seconds=elapsed,**hashes(array)))
    for path in paths:
        data=Path(path).read_bytes()
        if data.startswith(BUNDLE):
            bundle=Reader(data[len(BUNDLE):])
            shape=json.loads(bytes(bundle.packet()))
            mask=mask_unpack(bundle.packet(),shape)
            while bundle.at<len(bundle.b):
                decode_volume(bytes(bundle.packet()),mask)
        else:
            decode_volume(data)
    return recon,perf_counter()-start


def proof(out,recon,wall):
    ds,case=out['dataset'],out['case']
    results={}
    for row in recon:
        mode=row['mode']
        recovered=np.load(row['path'],allow_pickle=False)
        original,_=load_file(ds,case,mode)
        expected=out['expected'][mode]
        assert hashes(original)==expected
        shape_match=original.shape==recovered.shape
        dtype_match=original.dtype==recovered.dtype
        match=shape_match and dtype_match
        if match:
            scalar='u'+str(original.dtype.itemsize)
            unequal=original.view(scalar)!=recovered.view(scalar)
            count=int(np.count_nonzero(unequal))
            maximum=float(np.max(np.abs(original[unequal].astype('f8')-recovered[unequal].astype('f8')))) if count else 0.
        else:
            count,maximum=int(original.size),None
        results[mode]=dict(shape_match=shape_match,dtype_match=dtype_match,mismatch_count=count,max_abs_error=maximum,
                          source_voxel_sha256=expected['sha256'],decoded_voxel_sha256=row['sha256'],
                          decoder_assets_sha256=sha_bytes(json.dumps(out['assets'][mode],sort_keys=True).encode()),
                          seconds=row['seconds'])
        if not match or count or expected['sha256']!=row['sha256']:
            raise ValueError(f'Reconstruction mismatch {ds}/{case}/{out["tag"]}/{mode}: {count}')
        Path(row['path']).unlink()
    if set(results)!=set(out['expected']):
        raise ValueError('Decoded sequence set differs')
    out.update(exact=results,decode_wall_seconds=wall,physical_bytes=sum(x['bytes'] for x in out['streams']))
    return out


def initialize_process():
    vc.pilot.initialize()


def register(manifest):
    registry=STUDY/'configs/experiment_registry.json'
    current=dict(configurations=CONF,groups={k:list(v) for k,v in GROUPS.items()},
                 pair_unit='subject',endpoint='complete physical bpv',case_manifest_sha256=digest(STUDY/'manifests/case_manifests.json'))
    if registry.exists():
        prior=read(registry)
        assert prior['case_manifest_sha256']==current['case_manifest_sha256']
        if prior!=current:
            for key in ('configurations','groups'):
                if any(current[key].get(k)!=v for k,v in prior[key].items()):
                    raise ValueError('Registered configuration changed')
            revision=sha_bytes(json.dumps(prior,sort_keys=True).encode())[:12]
            write(STUDY/'configs'/f'experiment_registry_prior_{revision}.json',prior,immutable=True)
    write(registry,current)
    counts={g:len(tags)*len(manifest['test'][CONF[tags[0]]['dataset']]) for g,tags in GROUPS.items()}
    write(STUDY/'configs/configuration_deduplication.json',
          dict(aliases=ALIASES,case_config_counts=counts,nested_additional=3*2*len(manifest['test']['brats'])))


@contextmanager
def group_lock(phase,scope):
    import psutil
    lock=STUDY/'logs'/f'{scope}-{phase}.lock'
    this=psutil.Process()
    while True:
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:
            try:
                state=read(lock)
                current=psutil.Process(state['pid'])
                if current.create_time()!=state['created']:
                    lock.unlink(missing_ok=True)
            except psutil.NoSuchProcess:
                lock.unlink(missing_ok=True)
            except (FileNotFoundError,json.JSONDecodeError):
                pass
            sleep(5)
            continue
        with os.fdopen(fd,'w',encoding='utf-8') as token:
            json.dump(dict(pid=this.pid,created=this.create_time()),token)
        break
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def run(phase,scope,device,limit=None,selected=None):
    manifest=freeze_cases()
    register(manifest)
    initialize_process()
    prepare_template()
    tags=tuple(t for t in GROUPS[phase] if selected is None or t in selected)
    ds=CONF[tags[0]]['dataset']
    cases=[manifest['pilot'][ds]] if scope=='pilot' else manifest['test'][ds]
    jobs=[(c,tags,0) for c in cases[:limit]]
    if phase=='brats' and scope=='test' and selected is None:
        jobs.extend((c,('D0','D3'),n) for n in (1,2,3) for c in cases[:limit])
    archive=STUDY/'logs/failures.jsonl'
    def pending_jobs():
        for case,choices,n in jobs:
            pending=[]
            for tag in choices:
                p=path_for(scope,tag,case,n)
                if tag=='D0' and n and not p.exists():
                    reuse=verified_independent_prefix(scope,case,n)
                    if reuse is not None:
                        write(p,reuse)
                if p.exists():
                    cache=read(p)
                    if cache['config']==CONF[tag] and all(digest(Path(s['path']))==s['sha256'] for s in cache['streams']):
                        continue
                    raise ValueError(f'Existing result or stream changed: {p}')
                pending.append(tag)
            if pending:
                yield case,pending,n

    with ProcessPoolExecutor(1,initializer=initialize_process) as encoder, ProcessPoolExecutor(1,initializer=initialize_process) as decoder:
        cursor=iter(pending_jobs())
        next_job=next(cursor,None)
        future=encoder.submit(encoded_case,scope,*next_job,device) if next_job else None
        while future is not None:
            case,pending,n=next_job
            try:
                generated=future.result()
                next_job=next(cursor,None)
                future=encoder.submit(encoded_case,scope,*next_job,device) if next_job else None
                for tag,out in generated.items():
                    directory=STUDY/'caches/decoded'/scope/tag/(str(case)+(f'-k{n}' if n else ''))
                    directory.mkdir(parents=True,exist_ok=True)
                    decoded,wall=decoder.submit(decode_paths,out['paths'],device,directory).result()
                    result=proof(out,decoded,wall)
                    write(path_for(scope,tag,case,n),result)
                    print('verified',scope,tag,case,sum(result['voxels'].values()),result['physical_bytes'],flush=True)
            except Exception:
                with archive.open('a',encoding='utf-8') as file:
                    file.write(json.dumps(dict(case=case,scope=scope,tags=pending,traceback=traceback.format_exc()))+'\n')
                raise


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=GROUPS)
    p.add_argument('--scope',choices=['pilot','test'],default='test')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--limit',type=int)
    p.add_argument('--tags',nargs='+',choices=CONF)
    a=p.parse_args()
    with group_lock(a.group,a.scope):
        run(a.group,a.scope,a.device,a.limit,a.tags)
