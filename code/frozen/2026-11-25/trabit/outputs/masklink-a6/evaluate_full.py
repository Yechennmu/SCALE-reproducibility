"""Evaluate A6 on the frozen full TRABIT and BraTS cohorts."""
from itertools import zip_longest

from codec_a6 import HERE, RELEASE, digest, impl, read, write
from evaluate_pilot import run, summarize

COUNTS = {'trabit':30, 'brats':500}


def lock_full():
    trabit_protocol=read(impl.TRABIT/'protocol.json')
    brats_protocol=read(impl.DOMAINS/'frozen-test-protocol.json')
    trabit_cases=trabit_protocol['official']
    brats_slots=[tuple(row) for row in brats_protocol['datasets']['brats']['test']]
    if len(set(trabit_cases))!=30 or len(set(brats_slots))!=500:
        raise ValueError('Unexpected frozen full cohorts')
    if brats_slots!=impl.domain.jobs('brats','test'):
        raise ValueError('BraTS test split differs from the frozen manifest')

    trabit_old={r['scan']:r for r in read(impl.TRABIT/'official-results.json')['cases']}
    trabit_jpeg={int(r['scan_id']):r for r in read(impl.OLD/'official-results.json')['cases']}
    trabit_jobs=[]
    for case in trabit_cases:
        old=trabit_old[case]
        comparison=trabit_jpeg[case]
        jpeg=comparison['methods']['jpegxl']
        if (not old['gpu_decoded_gpu_exact'] or not jpeg['exact'] or
                old['source_sha256']!=comparison['source_sha256'] or jpeg['decoded_sha256']!=old['source_sha256']):
            raise ValueError(f'TRABIT pairing evidence differs for {case}')
        trabit_jobs.append(dict(scope='full',dataset='trabit',case=case,modality='T1',
                                sha256=old['source_sha256'],voxels=old['voxels'],
                                original_bytes=old['bytes'],jpegxl_bytes=jpeg['bytes']))

    brats_old={(r['dataset'],r['case'],r['mode']):r
               for r in read(impl.DOMAINS/'test-volumes.json') if r['dataset']=='brats'}
    if set(brats_old)!=set(brats_slots):
        raise ValueError('BraTS matched baseline coverage differs')
    brats_jobs=[]
    for dataset,case,modality in brats_slots:
        row=brats_old[dataset,case,modality]
        if not row['exact']:
            raise ValueError(f'BraTS baseline unverified for {case}/{modality}')
        brats_jobs.append(dict(scope='full',dataset=dataset,case=case,modality=modality,
                               sha256=row['source_sha'],voxels=row['voxels'],
                               original_bytes=row['bytes'],jpegxl_bytes=row['jpegxl']))

    tasks=[job for pair in zip_longest(trabit_jobs,brats_jobs) for job in pair if job is not None]
    manifest=dict(release_sha256=digest(RELEASE),
                  cases={'trabit':trabit_cases,'brats':list(dict.fromkeys(case for _,case,_ in brats_slots))},
                  volumes=tasks)
    write(HERE/'full-manifest.json',manifest,immutable=True)
    return manifest


if __name__=='__main__':
    plan=lock_full()
    print('frozen full evaluation',COUNTS,flush=True)
    run(plan)
    summarize(plan,stem='full',counts=COUNTS)
