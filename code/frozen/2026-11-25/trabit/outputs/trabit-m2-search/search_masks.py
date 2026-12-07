"""Screen per-layer and block masks and check the template from the training cohort."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from benchmark_slices import get_source, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.codec_root.resolve()))
    from medlossless.bitstream_p1 import FRAME
    from slice_codec import MASK_MODES, MASK_BLOCKS, BLOCK_MODES, encode_mask, decode_mask

    split=json.loads((args.cache/'split.json').read_text())
    first=split['train'][0]
    template=get_source(args.cache,first)!=0
    digest=sha256(np.packbits(template,bitorder='little')).hexdigest()
    matching={key:[case for case in split[key] if np.array_equal(template,get_source(args.cache,case)!=0)]
              for key in ('train','validation')}
    args.output.mkdir(parents=True,exist_ok=True)
    save_json(args.output/'mask-template-audit.json',dict(template_scan_id=first,packed_mask_sha256=digest,
                                                          matching=matching))
    candidates=[(block,mode) for block in MASK_BLOCKS for mode in (MASK_MODES if block==1 else BLOCK_MODES)]
    rows={pair:dict(block=pair[0],mode=pair[1],bytes=0,seconds=0.) for pair in candidates}
    for case in split['validation']:
        mask=get_source(args.cache,case)!=0
        for block,mode in candidates:
            t0=perf_counter()
            sizes=[]
            for start in range(0,len(mask),block):
                group=mask[start] if block==1 else mask[start:start+block]
                if not group.any():
                    sizes.append(0)
                    continue
                payload=encode_mask(group,mode)
                if not np.array_equal(decode_mask(payload,group.shape,mode),group):
                    raise ValueError(f'{case}: mask reconstruction mismatch')
                sizes.append(len(payload)+FRAME.size)
            row=rows[block,mode]
            header=len(json.dumps(sizes,separators=(',',':')))+len(f',"mask_block":{block},"mask_lengths":')
            row['bytes']+=sum(sizes)+(header if block>1 else 0)
            row['seconds']+=perf_counter()-t0
        print(f'Completed validation mask for scan {case}',flush=True)
    save_json(args.output/'mask-block-search.json',dict(cases=split['validation'],
              candidates=sorted(rows.values(),key=lambda row:row['bytes'])))


if __name__=='__main__':
    main()
