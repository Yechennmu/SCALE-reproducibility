"""Place a source-derived mask in each archived TRABIT stream."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys

import imagecodecs
import numpy as np
import zstandard

DATASET = "trabit-per-volume"
MAGIC = b"MLAB0001"
LENGTH = struct.Struct("<I")
PROJECT = Path.home() / "Documents/Codex/2026-11-25/trabit"
RELEASE_ROOT = PROJECT / "outputs/masklink-a6"
ARCHIVE = PROJECT / "work/masklink-a6/full/trabit"
CACHE = PROJECT / "work/trabit-m2/cache"
WORK = Path(__file__).resolve().parent / "trabit_per_volume"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packet(data):
    return LENGTH.pack(len(data)) + data


def take(data, offset):
    end = offset + LENGTH.size + LENGTH.unpack_from(data, offset)[0]
    if end > len(data):
        raise ValueError("Truncated packet")
    return data[offset + LENGTH.size:end], end


def source(case):
    return np.load(CACHE / f"{int(case):08d}.npy", allow_pickle=False)


def rebuild(row):
    case = row["case"]
    raw = (ARCHIVE / case / "T1.stream").read_bytes()
    q = source(case)
    assert raw.startswith(MAGIC) and sha(raw) == row["stream_sha256"]
    assert sha(q.tobytes()) == row["sha256"]
    old_mask, outer_at = take(raw, len(MAGIC))
    extra, outer_at = take(raw, outer_at)
    assert not old_mask
    inner = imagecodecs.brotli_decode(raw[outer_at:],out=32*1024**2)
    head_bytes, inner_at = take(inner, 0)
    hdr = json.loads(head_bytes)
    assert hdr["config"]["dataset"] == "trabit" and hdr["refs"] == [None, None]
    assert list(q.shape) == hdr["shape"] and q.dtype.str == hdr["dtype"]
    template_path = RELEASE_ROOT / "assets/trabit-mask.packbits"
    template_packed = zstandard.ZstdDecompressor().decompress(template_path.read_bytes())
    packed = np.packbits(q != 0, bitorder="little").tobytes()
    assert packed == template_packed
    mask = zstandard.ZstdCompressor(level=9).compress(packed)
    hdr["config"]["dataset"] = DATASET
    del hdr["assets"]["template"]
    new_head = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode()
    compressed = imagecodecs.brotli_encode(packet(new_head) + inner[inner_at:], level=11)
    new = MAGIC + packet(mask) + packet(extra) + compressed
    checked_mask, at = take(new,len(MAGIC))
    checked_extra, at = take(new,at)
    checked_inner = imagecodecs.brotli_decode(new[at:],out=32*1024**2)
    checked_head, checked_inner_at = take(checked_inner,0)
    assert zstandard.ZstdDecompressor().decompress(checked_mask) == packed
    assert checked_head == new_head and checked_extra == extra
    assert checked_inner[checked_inner_at:] == inner[inner_at:]
    stream = WORK / "streams" / f"{case}.stream"
    stream.write_bytes(new)
    return {"case":case, "voxels":int(row["voxels"]), "source_sha256":row["sha256"],
            "original_bytes":len(raw), "bytes":len(new), "mask_bytes":len(mask),
            "original_stream_sha256":row["stream_sha256"], "stream_sha256":sha(new),
            "unchanged_inner_payload_sha256":sha(inner[inner_at:])}


def rebuild_all():
    with (RELEASE_ROOT/"full-volumes.csv").open(encoding="utf-8-sig",newline="") as file:
        rows=[row for row in csv.DictReader(file) if row["dataset"]=="trabit"]
    assert len(rows)==30 and all(r["exact"]=="True" for r in rows)
    with ThreadPoolExecutor(5) as pool:
        records=list(pool.map(rebuild, rows))
    with (WORK/"volumes.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({k:sum(r[k] for r in records)
                      for k in ("voxels","original_bytes","bytes","mask_bytes")}),flush=True)


def profile():
    sys.path.insert(0,str(RELEASE_ROOT))
    import codec_a6
    codec_a6.impl.vc.pilot.initialize()
    release=codec_a6.read(codec_a6.RELEASE)
    preset=release["datasets"]["trabit"]
    preset["config"]["dataset"]=DATASET
    del preset["assets"]["template"]
    for asset in (*preset["assets"].values(), *release["libraries"].values(),
                  release["entrypoint"], release["code"]):
        path=PROJECT/asset["path"]
        if path.stat().st_size!=asset["bytes"] or codec_a6.digest(path)!=asset["sha256"]:
            raise ValueError(f"Frozen decoder dependency differs: {path}")
    for asset in preset["assets"].values():
        asset["path"]=str(PROJECT/asset["path"])
    return codec_a6, preset


def validate(case_ids=None):
    codec, preset=profile()
    selected=set(case_ids or ())
    with (WORK/"volumes.csv").open(encoding="utf-8",newline="") as file:
        for row in csv.DictReader(file):
            case=row["case"]
            if selected and case not in selected:
                continue
            proof=WORK/"verified"/f"{case}.json"
            raw=(WORK/"streams"/f"{case}.stream").read_bytes()
            assert sha(raw)==row["stream_sha256"]
            if proof.exists():
                assert json.loads(proof.read_text())["stream_sha256"]==row["stream_sha256"]
                continue
            array,_=codec.impl.decode(raw,"cuda",{},presets={DATASET:preset},
                                      expected_stream=(DATASET,"T1"))
            q=source(case)
            assert array.shape==q.shape and array.dtype==q.dtype
            assert sha(array.tobytes())==row["source_sha256"]
            info={"case":case, "exact":True, "stream_sha256":row["stream_sha256"],
                  "source_sha256":row["source_sha256"], "torch":codec.impl.torch.__version__}
            proof.write_text(json.dumps(info)+"\n",encoding="utf-8")
            print(case,"verified",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("rebuild","verify","decode"))
    parser.add_argument("--case",action="append")
    parser.add_argument("--input",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.action=="decode":
        if args.input is None or args.output is None:
            parser.error("decode requires --input and --output")
        codec,preset=profile()
        array,_=codec.impl.decode(args.input.read_bytes(),"cuda",{},presets={DATASET:preset},
                                  expected_stream=(DATASET,"T1"))
        with args.output.open("wb") as output:
            np.save(output,array,allow_pickle=False)
        sys.exit(0)
    (WORK/"streams").mkdir(parents=True,exist_ok=True)
    (WORK/"verified").mkdir(exist_ok=True)
    if args.action=="rebuild":
        rebuild_all()
    else:
        validate(args.case)

