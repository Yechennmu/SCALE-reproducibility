"""Standalone CLI for G0 and P1a C0/C1 lossless codecs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .bitstream import parse_container
from .codec_g0 import decode as decode_g0, encode as encode_g0
from .bitstream_p1 import MAGIC as P1_MAGIC, parse_container as parse_p1_container
from .codec_learned import decode as decode_learned, encode as encode_learned


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    encoder = commands.add_parser("encode")
    learned_encoder = commands.add_parser("encode-learned")
    ct_encoder = commands.add_parser("encode-ct")
    ct_audit = commands.add_parser("audit-ct")
    cache_ct = commands.add_parser("cache-ct")
    decoder = commands.add_parser("decode")
    for command in (encoder, learned_encoder, ct_encoder, decoder):
        command.add_argument("--in", dest="source", type=Path, required=True)
        command.add_argument("--out", dest="destination", type=Path, required=True)
    ct_audit.add_argument("--in", dest="source", type=Path, required=True)
    cache_ct.add_argument("--run-dir", type=Path, required=True)
    cache_ct.add_argument("--data-root", type=Path, required=True)
    for command in (ct_encoder, ct_audit):
        command.add_argument("--series-uid")
    for command in (encoder, ct_encoder):
        command.add_argument("--group", type=int, default=8)
        command.add_argument("--levels", type=int, default=3)
        command.add_argument("--scale-factor", default="1.0")
    encoder.add_argument("--bits-stored", type=int, default=16)
    encoder.add_argument("--slope", default="1")
    encoder.add_argument("--intercept", default="0")
    learned_encoder.add_argument("--model", type=Path, required=True)
    learned_encoder.add_argument("--variant", choices=("c0", "c1", "c0r", "c1r"), required=True)
    learned_encoder.add_argument("--bits-stored", type=int, default=16)
    learned_encoder.add_argument("--group", type=int, default=8)
    learned_encoder.add_argument("--levels", type=int, default=3)
    learned_encoder.add_argument("--slope", default="1")
    learned_encoder.add_argument("--intercept", default="0")
    decoder.add_argument("--model", type=Path)
    decoder.add_argument("--metadata-out", type=Path)
    args = parser.parse_args(argv)
    paths = [getattr(args, "source", None), getattr(args, "destination", None), getattr(args, "metadata_out", None)]
    resolved = [path.resolve() for path in paths if path is not None]
    if len(resolved) != len(set(resolved)):
        parser.error("input and output paths must differ")
    try:
        if args.operation == "cache-ct":
            from .lidc_cache import cache_cohort
            stats = cache_cohort(args.run_dir, args.data_root)
        elif args.operation in ("audit-ct", "encode-ct"):
            from .dicom_ct import read_ct
            pixels, geometry, audit = read_ct(args.source, args.series_uid)
            if args.operation == "audit-ct" or pixels is None:
                print(json.dumps(audit, sort_keys=True))
                return 0 if pixels is not None else 1
            selected = next(entry for entry in audit["series"] if entry["series_key"] == audit["selected_series"])
            first = geometry["slices"][0]
            stream, stats = encode_g0(
                pixels, selected["bits_stored"], group=args.group, levels=args.levels,
                slope=first["rescale_slope"], intercept=first["rescale_intercept"],
                scale_factor=args.scale_factor, ct_geometry=geometry,
            )
            args.destination.write_bytes(stream)
            stats["ct_audit"] = audit
        elif args.operation == "encode":
            pixels = np.load(args.source, allow_pickle=False)
            stream, stats = encode_g0(
                pixels, args.bits_stored, group=args.group, levels=args.levels,
                slope=args.slope, intercept=args.intercept, scale_factor=args.scale_factor,
            )
            args.destination.write_bytes(stream)
        elif args.operation == "encode-learned":
            pixels = np.load(args.source, allow_pickle=False)
            stream, stats = encode_learned(
                pixels, args.bits_stored, args.model, group=args.group, levels=args.levels,
                slope=args.slope, intercept=args.intercept,
            )
            args.destination.write_bytes(stream)
        else:
            stream = args.source.read_bytes()
            if stream[:8] == P1_MAGIC:
                if args.model is None:
                    raise ValueError("P1 decode requires --model")
                pixels, stats = decode_learned(stream, args.model)
            else:
                pixels, stats = decode_g0(stream)
            with args.destination.open("wb") as output:
                np.save(output, pixels, allow_pickle=False)
            if args.metadata_out is not None:
                if stream[:8] == P1_MAGIC:
                    metadata, _, _ = parse_p1_container(stream)
                else:
                    metadata, _, _ = parse_container(stream)
                args.metadata_out.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(stats, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
