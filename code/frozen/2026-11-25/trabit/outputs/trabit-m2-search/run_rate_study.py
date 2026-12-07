"""Freeze rate-first candidates, then measure complete validation and official test streams."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_slices import (aggregate, get_source, initialize, query_set, run_encoding, run_queries, save_json)


def companion(source, destination, cache, template_scan):
    from slice_codec import encode_mask

    payload = torch.load(source, map_location='cpu', weights_only=True)
    mask = get_source(cache, template_scan) != 0
    payload.update(trabit_mask_zstd=encode_mask(mask, 'pack-zstd-19'),
                   trabit_mask_shape=list(mask.shape))
    temporary = destination.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(destination)
    return len(payload['trabit_mask_zstd'])


def build_profiles(cache, weights, out):
    source = out/'rate-profiles.json'
    if source.exists():
        profiles = json.loads(source.read_text())
        for profile in profiles.values():
            if sha256((out/profile['checkpoint']).read_bytes()).hexdigest() != profile['checkpoint_sha256']:
                raise ValueError('Bundled rate-study checkpoint checksum mismatch')
        return profiles
    geometry = json.loads((out/'geometry-search.json').read_text())
    residual = json.loads((out/'residual-search.json').read_text())
    masks = json.loads((out/'mask-block-search.json').read_text())['candidates']
    template = json.loads((out/'mask-template-audit.json').read_text())
    tuning = json.loads((weights/f'{geometry["initial"]["name"]}-profile-trial.json').read_text())
    checkpoint = out/'trabit-m2-rate.pt'
    mask_bytes = companion(weights/geometry['initial']['checkpoint'],checkpoint,cache,template['template_scan_id'])
    common = dict(checkpoint=checkpoint.name,checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                  width=geometry['initial']['settings']['width'], mask_template=True,
                  mask_template_bytes=mask_bytes,mask_block=masks[0]['block'],mask_mode=masks[0]['mode'],
                  hybrid_jpegls=True)
    base = dict(common, levels=tuning['winner']['levels'],
                rice_mixed=tuning['tables']['mixed'],rice_reset=tuning['tables']['reset'],
                coarse_mode=geometry['best']['coarse_mode'])
    expanded = dict(common, levels=geometry['best']['levels'],coarse_mode=geometry['best']['coarse_mode'],
                    **{f'rice_{key}':geometry['rice'][key] for key in ('mixed','reset')},
                    **{f'geometry_{key}':geometry['geometry'][key] for key in ('mixed','reset')})
    entropy = {f'residual_{key}':[[phase['selected']['method'] for phase in row] for row in residual[key]]
               for key in ('mixed','reset')}
    profiles = {'original-neighborhood':base,'expanded-neighborhood':expanded}
    if any(method != ['rice'] for table in entropy.values() for phase in table for method in phase):
        profiles['expanded-rans']=dict(expanded,**entropy)
    save_json(source,profiles)
    return profiles


def partial_checks(cache, stream_dir, cases, checkpoint, profile, interval, threads):
    from slice_codec import verified_model

    # Shorten the official validation of the unbounded chain without using it as a selection criterion.
    selected = cases if interval else cases[::5]
    targets = query_set(cache, selected, 3 if interval == 1 else 1)
    model = profile['checkpoint_sha256'],verified_model(checkpoint,profile['checkpoint_sha256'])
    return run_queries(cache,stream_dir,targets,checkpoint,model,interval,threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=('validation','test'),required=True)
    parser.add_argument('--jobs',type=int,default=6)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    codec=args.codec_root.resolve()
    cache=args.cache.resolve()
    initialize(codec)
    from slice_codec import INTERVALS
    out=args.output.resolve()
    profiles=build_profiles(cache,args.weights,out)
    split=json.loads((cache/'split.json').read_text())
    cases=split[args.phase]
    run=args.run.resolve()/f'rate-{args.phase}'
    if args.phase == 'validation':
        results={}
        for name,profile in profiles.items():
            checkpoint=out/profile['checkpoint']
            rows=run_encoding(codec,cache,run/name,cases,checkpoint,profile,INTERVALS,
                              args.jobs,False,args.threads)
            results[name]=dict(profile=profile,rates=aggregate(rows,INTERVALS,checkpoint),cases=rows)
            print(name,results[name]['rates'],flush=True)
            save_json(out/'rate-validation-progress.json',results)
        trials=[dict(name=name,**row) for name,result in results.items() for row in result['rates']]
        rate=min(trials,key=lambda row:row['bytes'])
        independent=min((row for row in trials if row['interval']==1),key=lambda row:row['bytes'])
        selected=dict(lowest_rate=rate,independent=independent)
        save_json(out/'rate-validation.json',dict(results=results,selected=selected,
                  criteria='lowest full validation stream bytes, with an independent-slice comparator'))
        print('Rate selection:',selected,flush=True)
    else:
        selected=json.loads((out/'rate-validation.json').read_text())['selected']
        grouped={}
        for choice in selected.values():
            grouped.setdefault(choice['name'],set()).add(choice['interval'])
        results={}
        for name,intervals in grouped.items():
            profile=profiles[name]
            checkpoint=out/profile['checkpoint']
            stream_dir=run/name
            intervals=tuple(sorted(intervals))
            rows=run_encoding(codec,cache,stream_dir,cases,checkpoint,profile,intervals,
                              args.jobs,True,args.threads)
            measures=[partial_checks(cache,stream_dir,cases,checkpoint,profile,interval,args.threads)
                      for interval in intervals]
            results[name]=dict(profile=profile,rates=aggregate(rows,intervals,checkpoint),partial=measures,cases=rows)
            print(name,results[name]['rates'],flush=True)
        save_json(out/'rate-test-results.json',dict(selected=selected,results=results,
                  full_volume_processes=args.jobs,torch_threads_per_process=args.threads,
                  decoded_slices_verified=True))


if __name__=='__main__':
    main()
