"""Encode or decode a full native TRABIT .npy with the frozen rate-tuned codec."""
import argparse
from pathlib import Path
from time import perf_counter
from tuned_codec import HERE, pilot, np, encode_layers, extract, decode, verified_model

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['encode','decode'])
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--variant',choices=['extended','original_neighborhood'],default='extended')
    args=parser.parse_args()
    pilot.initialize()
    profile=pilot.read_json(pilot.TRAINED/'selected-profile.json')
    checkpoint=pilot.TRAINED/profile['checkpoint']
    if args.operation=='encode':
        cfg=pilot.read_json(HERE/'protocol.json')['selection'][args.variant]['config']
        model=verified_model(checkpoint,profile['checkpoint_sha256'])
        array=np.load(args.source,allow_pickle=False)
        mode=cfg.get('extension')
        start=perf_counter()
        layers=extract(array,model,profile,'deep' if mode in ('deep','aligned','history') else bool(mode))
        stream=encode_layers(array,layers,profile,cfg)
        elapsed=perf_counter()-start
        args.destination.write_bytes(stream)
        print(f'{len(stream)} bytes, {8*len(stream)/array.size:.6f} bpv, {elapsed:.3f} encode seconds')
    else:
        stream=args.source.read_bytes()
        start=perf_counter()
        array=decode(stream,checkpoint)
        elapsed=perf_counter()-start
        with args.destination.open('wb') as f:
            np.save(f,array,allow_pickle=False)
        print(f'{elapsed:.3f} decode seconds, SHA-256 {pilot.digest(array)}')
