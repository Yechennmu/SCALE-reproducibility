"""Run independent-process A6 encode and decode on a synthetic ZYX array."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    device = parser.parse_args().device
    root = Path(__file__).resolve().parents[1]
    core = root / 'code/frozen/2026-11-25/trabit'
    codec = core / 'outputs/masklink-a6/codec_a6.py'
    original = np.zeros((4, 32, 32), '<i2')
    original[:, 4:28, 4:28] = np.random.default_rng(42).integers(
        -120, 1200, size=(4, 24, 24), dtype='<i2')
    with TemporaryDirectory() as tmp:
        source, stream, restored = (Path(tmp) / name for name in ('source.npy', 'image.stream', 'decoded.npy'))
        np.save(source, original, allow_pickle=False)
        subprocess.run([sys.executable, str(codec), 'encode', '--dataset', 'brats', '--modality', 't1',
                        '--input', str(source), '--output', str(stream), '--device', device], cwd=core, check=True)
        subprocess.run([sys.executable, str(codec), 'decode', '--input', str(stream),
                        '--output', str(restored), '--device', device], cwd=core, check=True)
        decoded = np.load(restored, allow_pickle=False)
        if decoded.dtype != original.dtype or decoded.shape != original.shape or decoded.tobytes() != original.tobytes():
            raise ValueError('Decoded array differs from the synthetic source')
        print(f'Bit-exact {device} decoding verified for {decoded.size} voxels, {stream.stat().st_size} stream bytes.')


if __name__ == '__main__':
    main()
