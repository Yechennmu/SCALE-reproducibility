"""Resource amortization and frozen device evidence from verified cohort files."""
import csv
from collections import defaultdict
from study_inputs import *
import numpy as np


def write_csv(name,rows):
    rows=list(rows)
    fieldnames=list(dict.fromkeys(k for row in rows for k in row))
    path=STUDY/'tables'/name
    with path.open('w',encoding='utf-8',newline='') as file:
        csv_writer=csv.DictWriter(file,fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def inventory():
    import torch
    import zstandard as zstd
    source=read(TRABIT/'protocol.json')
    domain_lock=read(DOMAINS/'frozen-test-protocol.json')
    trab_profile=read(TRABIT_M2/'selected-profile.json')
    case_assets={'trabit':[
        dict(path=str(TRABIT_M2/trab_profile['checkpoint']),kind='weights_and_template',parameters=198274),
        dict(path=str(TRABIT/source['config']['calibrator']),kind='weights',parameters=213602),
        dict(path=str(TRABIT/'stencil.dll'),kind='library',parameters=0),
        dict(path=str(PREVIOUS/'range.dll'),kind='library',parameters=0)]}
    for dataset,data in domain_lock['datasets'].items():
        case_assets[dataset]=[a for a in data['resources'].values() if '-single.pt' not in a['path']]
    rows=[]
    for ds,assets in case_assets.items():
        for asset in assets:
            path=Path(asset['path'])
            row=dict(dataset=ds,name=path.name,path=str(path),sha256=digest(path),
                     parameters=asset['parameters'],kind=asset['kind'],disk_bytes=path.stat().st_size,
                     zstd19_bytes=len(zstd.ZstdCompressor(level=19).compress(path.read_bytes())))
            if asset['parameters']:
                state=torch.load(path,map_location='cpu',weights_only=True)
                tensors=state.get('state_dict',state).values()
                row['theoretical_tensor_bytes']=sum(x.numel()*x.element_size() for x in tensors if isinstance(x,torch.Tensor))
                row['embedded_mask_template_bytes']=trab_profile['mask_template_bytes'] if asset['kind']=='weights_and_template' else 0
            rows.append(row)
    write_csv('frozen_resource_accounting.csv',rows)
    return rows


def amortization(assets):
    pools=defaultdict(dict)
    for r in read(TRABIT/'official-results.json')['cases']:
        pools['trabit'][str(r['scan'])]=[r['bytes'],r['voxels']]
    paired=set(domain.partitions()['ixi']['test'])
    for r in read(DOMAINS/'test-volumes.json'):
        if r['dataset']=='ixi' and r['case'] not in paired:
            continue
        entry=pools[r['dataset']].setdefault(r['case'],[0,0])
        entry[0]+=r['bytes']
        entry[1]+=r['voxels']
    rows=[]
    for ds,pool in pools.items():
        resource={k:sum(r['disk_bytes'] for r in assets if r['dataset']==ds and (k==3 or r['kind']!='library'))
                  for k in (2,3)}
        sample=np.array([pool[c] for c in ranked(pool,ds+'-resource')],'f8')
        for n in sorted({1,3,5,10,30,50,100,500,1000,len(sample)}):
            measured=n<=len(sample)
            b,v=sample[:n].sum(0) if measured else sample.mean(0)*n
            rows.append(dict(dataset=ds,cases=n,actual_prefix=measured,
                             stream_bpv=8*b/v,weights_and_template_bpv=8*(b+resource[2])/v,
                             with_specialized_dll_bpv=8*(b+resource[3])/v))
    write_csv('resource_amortization.csv',rows)


if __name__=='__main__':
    amortization(inventory())
