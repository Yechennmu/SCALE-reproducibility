"""Describe strictly earlier TRABIT slice correlations on the locked cohort."""
import csv
import numpy as np
from study_inputs import *

def correlation(x,y):
    if x.size < 2:
        return None
    x=x.astype('f8',copy=False)
    y=y.astype('f8',copy=False)
    a=x-x.mean()
    b=y-y.mean()
    denominator=float(np.sqrt((a@a)*(b@b)))
    return float(a@b)/denominator if denominator else None


def run():
    records=[]
    for case in freeze_cases()['test']['trabit']:
        volume=np.load(CACHE/f'{case:08d}.npy',allow_pickle=False)
        for level in range(4):
            step=1<<level
            sub=volume[:,::step,::step].astype('i4')
            gradient=np.abs(sub[:,:,1:]-sub[:,:,:-1])
            for lag in range(1,5):
                ahead,prior=sub[lag:],sub[:-lag]
                shared=(ahead!=0)&(prior!=0)
                joint_gradient=shared[:,:,1:]&shared[:,:,:-1]
                records.append(dict(case=case,level=level,lag=lag,overlap=int(shared.sum()),
                             intensity_correlation=correlation(ahead[shared],prior[shared]),
                             gradient_correlation=correlation(gradient[lag:][joint_gradient],gradient[:-lag][joint_gradient])))
    with (STUDY/'tables/ablation_F_lag_statistics.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__=='__main__':
    run()
