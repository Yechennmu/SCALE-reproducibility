"""Run three paired whole-volume cases per dataset through the release codec."""
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from time import perf_counter
import csv

from codec_a6 import HERE, ROOT, RELEASE, atomic_data, decode_volume, encode_volume, initialize
from codec_a6 import digest, impl, read, write
from study_inputs import freeze_cases

WORK = ROOT/'work/masklink-a6/pilot'
EXPECTED = {'trabit':3, 'brats':12, 'ixi':6}


def lock_pilot():
    study = freeze_cases()
    selected = {
        'trabit':study['timing_cases'],
        'brats':[*study['test']['brats'][:2], study['test']['brats'][10]],
        'ixi':[next(case for case in study['test']['ixi'] if f'-{site}-' in case)
               for site in ('Guys','HH','IOP')],
    }
    volume_rows = read(impl.DOMAINS/'test-volumes.json')
    old_domain = {(r['dataset'],r['case'],r['mode']):r for r in volume_rows}
    old_trabit = {r['scan']:r for r in read(impl.TRABIT/'official-results.json')['cases']}
    jpegxl = {int(r['scan_id']):r for r in read(impl.OLD/'official-results.json')['cases']}
    tasks = []
    for index in range(3):
        for dataset in EXPECTED:
            case = selected[dataset][index]
            for modality in list(impl.domain.MODES.get(dataset,['T1'])):
                if dataset=='trabit':
                    old = old_trabit[case]
                    jpeg = jpegxl[case]['methods']['jpegxl']
                    assert old['gpu_decoded_gpu_exact'] and jpeg['exact']
                    assert jpegxl[case]['source_sha256']==old['source_sha256']==jpeg['decoded_sha256']
                    saved = dict(sha256=old['source_sha256'],voxels=old['voxels'],original_bytes=old['bytes'],
                                 jpegxl_bytes=jpeg['bytes'])
                else:
                    old = old_domain[dataset,case,modality]
                    assert old['exact']
                    saved = dict(sha256=old['source_sha'],voxels=old['voxels'],original_bytes=old['bytes'],
                                 jpegxl_bytes=old['jpegxl'])
                tasks.append(dict(dataset=dataset,case=case,modality=modality,**saved))
    lock = dict(release_sha256=digest(RELEASE),cases=selected,volumes=tasks,
                scope='Frozen pilot. Existing TRABIT timing cases, first two int16 plus first float32 from the locked BraTS ablation list, and first locked IXI case per site.')
    write(HERE/'pilot-manifest.json',lock,immutable=True)
    return lock


def folder(job):
    return WORK.with_name(job.get('scope','pilot'))/job['dataset']/str(job['case'])


def volume_id(job):
    return job['dataset'], job['case'], job['modality']


def load(job):
    dataset,case,modality = volume_id(job)
    if dataset=='trabit':
        return impl.np.load(impl.CACHE/f'{case:08d}.npy',allow_pickle=False)
    return impl.domain.load_volume(dataset,case,modality)


def encode_one(job):
    dataset,case,modality = volume_id(job)
    array = load(job)
    voxel_hash = impl.sha_bytes(array)
    if voxel_hash!=job['sha256'] or array.size!=job['voxels']:
        raise ValueError(f'Original source identity differs for {volume_id(job)}')
    impl.torch.cuda.synchronize()
    started = perf_counter()
    stream,ledger = encode_volume(array,dataset,modality)
    impl.torch.cuda.synchronize()
    elapsed = perf_counter()-started
    path = folder(job)/(modality+'.stream')
    atomic_data(path,stream)
    return dict(path=str(path),stream_sha256=impl.sha_bytes(stream),bytes=len(stream),shape=list(array.shape),
                dtype=array.dtype.str,encode_seconds=elapsed,ledger=ledger)


def independent_decode(path,dataset,modality):
    stream = path.read_bytes()
    impl.torch.cuda.synchronize()
    started = perf_counter()
    array = decode_volume(stream,expected=(dataset,modality))
    impl.torch.cuda.synchronize()
    return dict(decode_seconds=perf_counter()-started,sha256=impl.sha_bytes(array),
                dtype=array.dtype.str,shape=list(array.shape),stream_sha256=impl.sha_bytes(stream))


def proof_path(job):
    return folder(job)/(job['modality']+'.proof.json')


def run(lock, workers=2):
    todo = iter(job for job in lock['volumes'] if not proof_path(job).exists())
    pending = {}
    with ProcessPoolExecutor(workers,initializer=initialize) as enc, ProcessPoolExecutor(workers,initializer=initialize) as dec:
        def submit():
            job = next(todo,None)
            if job is not None:
                pending[enc.submit(encode_one,job)] = (job,None)
        for _ in range(workers):
            submit()
        while pending:
            done,_ = wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                job,encoding = pending.pop(future)
                result = future.result()
                if encoding is None:
                    pending[dec.submit(independent_decode,impl.Path(result['path']),job['dataset'],job['modality'])] = job,result
                    submit()
                else:
                    if any(result[k]!=encoding[k] for k in ('dtype','shape','stream_sha256')) or result['sha256']!=job['sha256']:
                        raise ValueError(f'Independent reconstruction differs for {volume_id(job)}')
                    proof=dict(job=job,**encoding,decode=result,exact=True,release_sha256=lock['release_sha256'])
                    write(proof_path(job),proof)
                    print('verified',*volume_id(job),f"{8*proof['bytes']/job['voxels']:.6f} bpv",flush=True)


def summarize(lock, stem='pilot', counts=EXPECTED):
    release=read(RELEASE)
    raw_rows=[]
    for task in lock['volumes']:
        row=read(proof_path(task))
        path=impl.Path(row['path'])
        if (row['job']!=task or not row['exact'] or row['release_sha256']!=lock['release_sha256'] or
            row['decode']['sha256']!=task['sha256'] or path.stat().st_size!=row['bytes'] or
            digest(path)!=row['stream_sha256']):
            raise ValueError('Cached pilot evidence identity differs')
        raw_rows.append(dict(**task,bytes=row['bytes'],encode_seconds=row['encode_seconds'],
                             decode_seconds=row['decode']['decode_seconds'],dtype=row['dtype'],
                             exact=row['exact'],stream_sha256=row['stream_sha256']))
    groups=defaultdict(list)
    for row in raw_rows:
        groups[row['dataset']].append(row)
    overview={}
    for dataset,rows in groups.items():
        n=len(rows)
        if n!=counts[dataset]:
            raise ValueError(f'Incomplete {dataset} pilot')
        voxels=sum(r['voxels'] for r in rows)
        totals={key:sum(r[key] for r in rows) for key in ('bytes','original_bytes','jpegxl_bytes')}
        resources=sum(a['bytes'] for a in release['datasets'][dataset]['assets'].values())
        libraries=sum(a['bytes'] for a in release['libraries'].values())
        overview[dataset]=dict(cases=len(lock['cases'][dataset]),volumes=n,voxels=voxels,**totals,
            bpv={k:8*v/voxels for k,v in totals.items()},resources=resources,libraries=libraries,
            inclusive_bpv=8*(totals['bytes']+resources+libraries)/voxels,
            parameters=release['datasets'][dataset]['parameters'],
            encode_seconds_per_volume=sum(r['encode_seconds'] for r in rows)/n,
            decode_seconds_per_volume=sum(r['decode_seconds'] for r in rows)/n,
            wins_vs_old=sum(r['bytes']<r['original_bytes'] for r in rows),
            wins_vs_jpegxl=sum(r['bytes']<r['jpegxl_bytes'] for r in rows))
    if set(overview)!=set(counts):
        raise ValueError('One or more requested cohorts are missing')
    write(HERE/f'{stem}-summary.json',overview)
    with (HERE/f'{stem}-volumes.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)
    print(overview,flush=True)


if __name__=='__main__':
    plan=lock_pilot()
    run(plan)
    summarize(plan)
