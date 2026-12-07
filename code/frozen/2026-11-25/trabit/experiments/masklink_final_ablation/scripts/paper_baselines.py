"""Link the historical BCM-Net reproduction to the actual locked TRABIT scans."""
from study_inputs import *
import csv


def main():
    previous=ROOT.parent/'ni-s/outputs/tmi-final'
    per_case=previous/'tables/per_subject_results.csv'
    resources=previous/'tables/resource_accounting.csv'
    with resources.open(encoding='utf-8',newline='') as file:
        bcm=next(r for r in csv.DictReader(file) if r['dataset']=='BCM-Net TRABIT2019')
    cases={str(c) for c in freeze_cases()['test']['trabit']}
    baseline={}
    with per_case.open(encoding='utf-8',newline='') as file:
        for row in csv.DictReader(file):
            if row['codec']=='BCM-Net' and row['dataset']=='TRABIT2019' and row['subject_id'] in cases:
                assert row['exact_match']=='True'
                baseline[row['subject_id']]=row
    assert baseline.keys()==cases
    size=sum(int(r['stream_bytes']) for r in baseline.values())
    vox=sum(int(r['voxel_count']) for r in baseline.values())
    return dict(name='BCM-Net',cases=len(cases),bpv=8*size/vox,parameters=int(bcm['tensor_parameters']),
                source=str(per_case),source_sha256=digest(per_case),size=size,voxels=vox,
                scope='Local paired historical reproduction; archived VTM base bytes and learned lossless residual bytes.')


if __name__=='__main__':
    summary=main()
    path=STUDY/'tables/trabit_external_capacity.csv'
    with path.open('w',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=summary)
        writer.writeheader()
        writer.writerow(summary)
    print(summary)
