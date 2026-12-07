"""Compare Rice, Laplace rANS, and generalized-Gaussian rANS before final rate tests."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from search_rate_geometry import assemble_samples
from search_weights import save_json


def signed_symbols(zigzag):
    return np.where(zigzag % 2 == 0, zigzag//2, -(zigzag//2)-1)


def approximate_bits(symbols, indexes, method):
    from residual_coding import rans_parameters

    coder, mapping = rans_parameters(*method)
    indexes = mapping[indexes]
    table = coder.model
    cdf = table.quantized_cdf.numpy()
    limit = table.cdf_length.numpy()[indexes]-2
    shifted = symbols-table.offset.numpy()[indexes]
    choice = np.where((shifted>=0)&(shifted<limit),shifted,limit)
    mass = cdf[indexes,choice+1]-cdf[indexes,choice]
    return np.sum(16-np.log2(mass)) + coder.bypass_bits(symbols,indexes)


def compare_phase(frames, stage, level, table, geometry, independent):
    from entropy_geometry import rice_indexes
    from residual_coding import METHODS, RICE, encode_residual

    indexed = [(signed_symbols(zigzag),rice_indexes(known,None if independent else previous,positions,
                stage,level,table,geometry)) for zigzag, known, previous, positions in frames]
    symbols = np.concatenate([row[0] for row in indexed])
    k = np.concatenate([row[1] for row in indexed])
    screen = sorted((float(approximate_bits(symbols,k,method)),method) for method in METHODS if method != RICE)
    shortlisted = (RICE, *(method for _,method in screen[:5]))
    sizes = [dict(method=method,bytes=sum(len(encode_residual(symbols,k,method)) for symbols,k in indexed))
             for method in shortlisted]
    return dict(selected=min(sizes,key=lambda row:row['bytes']),comparisons=sizes,frames=len(indexed),
                approximate_bits=[dict(method=method,bits=bits) for bits,method in screen])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--geometry',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.codec_root.resolve()))
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    from medlossless.codec_mri_flat import load_checkpoint

    chosen=json.loads(args.geometry.read_text())
    width=json.loads((args.weights/'weight-search.json').read_text())
    model,_=load_checkpoint(args.weights/chosen['initial']['checkpoint'])
    _,phases=assemble_samples(args.cache,width['split']['validation'],model.to('cuda:0'),'cuda:0')
    levels=chosen['best']['levels']
    results={}
    for group in ('mixed','reset'):
        results[group]=[]
        for level in range(levels):
            row=[compare_phase(phases[level,stage],stage,level,chosen['rice'][group]['phases'],
                               chosen['geometry'][group],group=='reset') for stage in ('A','B')]
            results[group].append(row)
            print(f'{group} level {level}: {[phase["selected"] for phase in row]}',flush=True)
    save_json(args.output,results)


if __name__=='__main__':
    main()
