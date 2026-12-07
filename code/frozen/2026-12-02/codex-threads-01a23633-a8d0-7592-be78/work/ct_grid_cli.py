"""Compress and restore signed-16 CT voxel stacks stored as Z,Y,X NumPy arrays."""
import argparse
from pathlib import Path
import ct_lattice
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("encode","decode"))
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.action=="encode":
        source=np.load(args.input,allow_pickle=False)
        data,_=ct_lattice.encode(source)
        with args.output.open("xb") as file:
            file.write(data)
    else:
        restored=ct_lattice.decode(args.input.read_bytes())
        with args.output.open("xb") as file:
            np.save(file,restored,allow_pickle=False)


if __name__=="__main__":
    main()
