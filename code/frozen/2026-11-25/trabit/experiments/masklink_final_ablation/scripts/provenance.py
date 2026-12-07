"""Capture code, environment, hardware and archive identity for the study package."""
import platform
import subprocess
from importlib.metadata import version
from study_inputs import *


def main():
    repo=Path('D:/chenye/medlossless_mri_frozen')
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    status=subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
    import torch
    import psutil
    tracked=[repo/'medlossless'/name for name in ('codec_mri_flat.py','codec_mri_flatfinal.py',
                                                'learned_model_mri_v2.py','rice_codec.py','polyphase.py','predictor.py')]
    records={
        'study_code':{p.name:digest(p) for p in sorted((STUDY/'scripts').glob('*.py'))},
        'linked_codec':{'checkout':str(repo),'commit':commit,'worktree_porcelain':status,
                        'files':{str(p.relative_to(repo)):digest(p) for p in tracked}},
        'frozen_locks':{str(p.relative_to(ROOT)):digest(p) for p in (TRABIT/'protocol.json',DOMAINS/'frozen-test-protocol.json')},
        'case_manifest':digest(STUDY/'manifests/case_manifests.json'),
        'platform':platform.platform(),'processor':platform.processor(),'python':platform.python_version(),
        'logical_cores':psutil.cpu_count(),'ram_bytes':psutil.virtual_memory().total,
        'gpu':torch.cuda.get_device_name(),'cuda_build':torch.version.cuda,
        'versions':{name:version(name) for name in ('numpy','torch','imagecodecs','nibabel','zstandard','scipy','matplotlib','psutil')},
        'threads':{'torch_intraop':2,'torch_interop':1,'blas_per_worker':1},
    }
    write(STUDY/'reproducibility/environment_and_code.json',records)


if __name__=='__main__':
    main()
