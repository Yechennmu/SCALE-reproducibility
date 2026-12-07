"""Select fixed-pipeline candidates on complete validation streams and verify the winner."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'trabit-m2-search'),str(HERE.parent/'trabit-m2')]
from benchmark_slices import aggregate, initialize, run_encoding, save_json


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_profile(baseline,candidate):
    fixed={'checkpoint','checkpoint_sha256','training_trial','validation_bpv','rice_mixed','rice_reset',
           'residual_mixed','residual_reset'}
    assert {k:v for k,v in baseline.items() if k not in fixed}=={k:v for k,v in candidate.items() if k not in fixed}
    for key in ('residual_mixed','residual_reset'):
        for left,right in zip(baseline[key],candidate[key]):
            assert all(item[0]==other[0] for item,other in zip(left,right)), 'changed a residual coder'


def full_candidate(row, baseline, tuned, work, codec, cache, split, jobs, threads):
    checkpoint=work/'weights'/row['checkpoint']
    assert digest(checkpoint)==row['sha256']
    changed=dict(tuned,checkpoint=row['checkpoint'],checkpoint_sha256=row['sha256'],
                 training_trial=row['name'])
    validate_profile(baseline,changed)
    interval=baseline['interval']
    print(f'Full validation for {row["name"]} with the tuned numeric profile',flush=True)
    rows=run_encoding(codec,cache,work/'validation'/row['name'],split['validation'],checkpoint,
                      changed,(interval,),jobs,False,threads)
    measured=aggregate(rows,(interval,),checkpoint)[0]
    return dict(name=row['name'],profile=changed,checkpoint=str(checkpoint),
                bytes=measured['bytes'],bpv=measured['bpv'],cases=rows)


def selection(cache,codec,work,out,origin,baseline,split,jobs,threads):
    validation=json.loads((origin/'rate-validation.json').read_text())
    entropy=json.loads((work/'entropy'/'entropy-search.json').read_text())
    weights=json.loads((work/'weights'/'weight-search.json').read_text())
    old=validation['selected']['lowest_rate']
    interval=baseline['interval']
    assert interval==old['interval']==0 and weights['split']==split
    assert sum(row['baseline_bytes'] for row in entropy['cases'])==old['bytes']
    assert {row['scan_id'] for row in entropy['cases']}==set(split['validation'])
    total_voxels=sum(row['voxels'] for row in entropy['cases'])
    original=origin/baseline['checkpoint']
    assert digest(original)==baseline['checkpoint_sha256']
    new=entropy['profile']
    validate_profile(baseline,new)
    base_bytes=old['bytes']
    tuned_bytes=entropy['validation_bytes']
    results=[dict(name='baseline',profile=baseline,checkpoint=str(original),bytes=base_bytes,bpv=8*base_bytes/total_voxels)]
    if tuned_bytes < base_bytes:
        results.append(dict(name='entropy-only',profile=new,checkpoint=str(original),bytes=tuned_bytes,
                            bpv=8*tuned_bytes/total_voxels))
    # Promote distinct checkpoint states that beat the original screening score.
    seen=set()
    for row in sorted(weights['trials'],key=lambda item:item['best']['phase_bytes']):
        if len([trial for trial in results if 'cases' in trial])>=2:
            break
        if row['best']['step']==0:
            continue
        if row['best']['phase_bytes']>=weights['baseline_phase_bytes'] or row['sha256'] in seen:
            continue
        seen.add(row['sha256'])
        results.append(full_candidate(row,baseline,new,work,codec,cache,split,jobs,threads))
        if row['name'].startswith('continue-'):
            parent_sha=row['settings']['initial_sha256']
            seen.add(parent_sha)
        save_json(work/'validation-progress.json',results)
    selected=min(results,key=lambda row:row['bytes'])
    target=out/'trabit-m2-tuned.pt'
    shutil.copyfile(selected['checkpoint'],target)
    profile=dict(selected['profile'],checkpoint=target.name,validation_bpv=selected['bpv'])
    assert digest(target)==profile['checkpoint_sha256']
    save_json(out/'selected-profile.json',profile)
    save_json(out/'validation-results.json',dict(cases=split['validation'],trials=results,
              selected=selected['name'],selected_bytes=selected['bytes'],selected_bpv=selected['bpv'],
              delta_bpv=selected['bpv']-old['bpv'],criterion='minimum complete validation stream bytes'))
    shutil.copyfile(work/'entropy'/'entropy-search.json',out/'entropy-search.json')
    shutil.copyfile(work/'weights'/'weight-search.json',out/'weight-search.json')
    print(f'Validation selected {selected["name"]}: {selected["bpv"]:.7f} bpv',flush=True)


def official(cache,codec,work,out,origin,baseline,split,jobs,threads):
    result=json.loads((out/'validation-results.json').read_text())
    profile=json.loads((out/'selected-profile.json').read_text())
    validate_profile(baseline,profile)
    checkpoint=out/profile['checkpoint']
    assert digest(checkpoint)==profile['checkpoint_sha256']
    previous=json.loads((origin/'rate-test-results.json').read_text())
    label=previous['selected']['lowest_rate']['name']
    reference=previous['results'][label]
    interval=profile['interval']
    original=next(row for row in reference['rates'] if row['interval']==interval)
    if result['selected']=='baseline':
        result_rows=reference['cases']
        measured=original
    else:
        result_rows=run_encoding(codec,cache,work/'test',split['test'],checkpoint,profile,
                                 (interval,),jobs,True,threads)
        measured=aggregate(result_rows,(interval,),checkpoint)[0]
    assert measured['full_exact_cases']==len(split['test'])==30
    assert {row['scan_id']:row['input_sha256'] for row in result_rows}=={
        row['scan_id']:row['input_sha256'] for row in reference['cases']}
    save_json(out/'test-results.json',dict(selected=result['selected'],profile=profile,
              summary=measured,target_bpv=2.0,target_met=measured['bpv']<2.0,
              baseline=original,delta_bpv=measured['bpv']-original['bpv'],cases=result_rows,
              verification='cached for identical baseline' if result['selected']=='baseline' else 'new full round trips'))
    print(json.dumps(measured,indent=2),flush=True)


def refine(work,out,baseline,split):
    path=out/'validation-results.json'
    selection=json.loads(path.read_text())
    profile_path=out/'selected-profile.json'
    candidate=json.loads((work/'joint-entropy'/'entropy-search.json').read_text())
    assert candidate['baseline_bytes']==selection['selected_bytes']
    assert set(split['validation'])=={row['scan_id'] for row in candidate['cases']}
    proposed=candidate['profile']
    validate_profile(baseline,proposed)
    assert digest(out/proposed['checkpoint'])==proposed['checkpoint_sha256']
    bpv=8*candidate['validation_bytes']/sum(row['voxels'] for row in candidate['cases'])
    name=selection['selected']+'+local'
    trial=dict(name=name,profile=proposed,bytes=candidate['validation_bytes'],bpv=bpv,
               cases=candidate['cases'])
    selection['trials'].append(trial)
    if trial['bytes'] < selection['selected_bytes']:
        trial['profile']['validation_bpv']=bpv
        prior=next(row for row in selection['trials'] if row['name']=='baseline')
        selection.update(selected=name,selected_bytes=trial['bytes'],selected_bpv=bpv,
                         delta_bpv=bpv-prior['bpv'])
        save_json(profile_path,trial['profile'])
    save_json(path,selection)
    shutil.copyfile(work/'joint-entropy'/'entropy-search.json',out/'joint-entropy-search.json')
    print(f'Final validation {selection["selected"]}: {selection["selected_bpv"]:.7f} bpv',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=('candidate','validation','refine','test'),required=True)
    parser.add_argument('--trial')
    parser.add_argument('--jobs',type=int,default=7)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    codec,cache,work,out=(path.resolve() for path in (args.codec_root,args.cache,args.run,args.output))
    initialize(codec)
    origin=HERE.parent/'trabit-m2-search'
    baseline=json.loads((origin/'selected-profiles.json').read_text())['lowest_rate']
    split=json.loads((cache/'split.json').read_text())
    out.mkdir(parents=True,exist_ok=True)
    if args.phase=='candidate':
        row=json.loads((work/'weights'/f'{args.trial}.json').read_text())
        tuned=json.loads((work/'entropy'/'entropy-search.json').read_text())['profile']
        result=full_candidate(row,baseline,tuned,work,codec,cache,split,args.jobs,args.threads)
        print(f'{args.trial}: {result["bpv"]:.7f} bpv',flush=True)
        return
    if args.phase=='refine':
        refine(work,out,baseline,split)
        return
    action=selection if args.phase=='validation' else official
    action(cache,codec,work,out,origin,baseline,split,args.jobs,args.threads)


if __name__=='__main__':
    main()
