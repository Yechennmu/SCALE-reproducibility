"""Main MaskLink A6 volumetric codec and immutable release manifest."""
from pathlib import Path
from copy import deepcopy
from functools import lru_cache
import argparse
import json
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ABLATION = ROOT / 'experiments/masklink_final_ablation'
sys.path.insert(0, str(ABLATION/'scripts'))

import ablation_codec as impl
from study_inputs import digest, read, write

RELEASE = HERE/'release.json'
MODALITIES = {'trabit':['T1'], **impl.domain.MODES}
SOURCES = {
    'trabit': (impl.TRABIT/'calibrator-final.pt', 'final'),
    'brats': (impl.DOMAINS/'brats-cal10800.pt', 'cal10800'),
    'ixi': (impl.DOMAINS/'ixi-cal10800.pt', 'cal10800'),
}


def atomic_data(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.part')
    temporary.write_bytes(data)
    temporary.replace(path)


def description(path):
    return {'path':str(path.relative_to(ROOT)), 'sha256':digest(path), 'bytes':path.stat().st_size}


def own_asset(source, name):
    target = HERE/'assets'/name
    fingerprint = digest(source)
    if not target.exists():
        atomic_data(target,source.read_bytes())
    if digest(target)!=fingerprint:
        raise ValueError(f'Model asset changed: {target}')
    return description(target)


def prepare():
    from calibrator import Calibrator
    release = {'version':'masklink-a6-v1','container':'MLAB0001',
               'architecture':'MED, context-only neural intensity and scale, per-volume fit, adaptive arithmetic',
               'code':description(Path(impl.__file__)),
               'entrypoint':description(Path(__file__)),
               'libraries':{p.name:description(p) for p in (impl.TRABIT/'stencil.dll',impl.PREVIOUS/'range.dll')},
               'datasets':{}}
    template = own_asset(ABLATION/'checkpoints/trabit-mask.packbits','trabit-mask.packbits')
    for dataset,(weight,arm) in SOURCES.items():
        expected = (read(impl.TRABIT/'protocol.json')['config']['calibrator_sha256']
                    if dataset=='trabit' else read(impl.DOMAINS/f'{dataset}-{arm}.json')['sha256'])
        if digest(weight)!=expected:
            raise ValueError(f'Unexpected checkpoint identity: {dataset}')
        model = Calibrator()
        model.load_state_dict(impl.torch.load(weight,map_location='cpu',weights_only=True))
        parameters = sum(t.numel() for t in model.parameters())
        assets = {'calibrator':own_asset(weight,f'{dataset}-calibrator.pt')}
        if dataset=='trabit':
            assets['template']=template
        settings = deepcopy(impl.SETTINGS)
        settings.update(calibrator=Path(assets['calibrator']['path']).name,calibrator_sha256=expected)
        release['datasets'][dataset] = {
            'config':impl.config(dataset,m2=False,arm=arm),
            'settings':settings,'modalities':MODALITIES[dataset],'assets':assets,
            'parameters':parameters,'source_checkpoint':description(weight),
        }
    write(RELEASE,release,immutable=True)
    return release


@lru_cache
def presets():
    release=read(RELEASE)
    resources=[release['code'],release['entrypoint'],*release['libraries'].values()]
    for preset in release['datasets'].values():
        resources.extend(preset['assets'].values())
    for item in resources:
        path=ROOT/item['path']
        if path.stat().st_size!=item['bytes'] or digest(path)!=item['sha256']:
            raise ValueError(f'Release dependency changed: {path}')
    for preset in release['datasets'].values():
        for item in preset['assets'].values():
            item['path']=str(ROOT/item['path'])
    return release['datasets']


def encode_volume(array,dataset,modality,device='cuda'):
    preset=presets()[dataset]
    if modality not in preset['modalities']:
        raise ValueError(f'{modality} is outside the {dataset} profile')
    array=impl.np.ascontiguousarray(array)
    mask=impl.domain.proxy(array)!=0 if dataset!='trabit' else None
    predictor=impl.Predictor(preset['config'],modality,device,{},mask,preset=preset)
    stream,ledger,_,_=impl.encode(array,predictor,modality)
    return stream,ledger


def decode_volume(stream,device='cuda',expected=None):
    array,_=impl.decode(stream,device,{},presets=presets(),expected_stream=expected)
    return array


def initialize():
    impl.vc.pilot.initialize()
    presets()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('prepare')
    for name in ('encode','decode'):
        command=commands.add_parser(name)
        command.add_argument('--input',required=True,type=Path)
        command.add_argument('--output',required=True,type=Path)
        command.add_argument('--device',choices=('cpu','cuda'),default='cuda')
        if name=='encode':
            command.add_argument('--dataset',choices=MODALITIES,required=True)
            command.add_argument('--modality',required=True)
    args=parser.parse_args()
    if args.command=='prepare':
        print(json.dumps(prepare(),indent=2))
    else:
        initialize()
        if args.command=='encode':
            source=impl.np.load(args.input,allow_pickle=False)
            payload,_=encode_volume(source,args.dataset,args.modality,args.device)
            atomic_data(args.output,payload)
        else:
            volume=decode_volume(args.input.read_bytes(),args.device)
            with args.output.open('wb') as file:
                impl.np.save(file,volume,allow_pickle=False)
