"""Probe conditional residual entropy on the two pre-existing development captures."""
import json
from pathlib import Path
import numpy as np

DEV = Path(r"C:\Users\chenye\Documents\Codex\2026-12-02\yo\work\masklink-entropy\development")


def frames(case):
    path = DEV / ("ct-" + case)
    meta = json.loads((path / "capture.json").read_text())
    with (path / "frames.bin").open("rb") as f:
        for index, (n, _) in enumerate(meta["frames"]):
            b = f.read(6*n)
            d = np.frombuffer(b, "<i2", n).astype("i4")
            p = np.frombuffer(b, "<i2", n, 2*n).astype("i4")
            k = np.frombuffer(b, "u1", n, 4*n).astype("i4")
            g = np.frombuffer(b, "u1", n, 5*n).astype("i4")
            yield index // meta["source_shape"][0], d, p, k, g


def main(case):
    hist = {}
    extras = count = 0
    for stage, d, p, k, g in frames(case):
        z = np.where(d < 0, -2*d-1, 2*d)
        shift = np.maximum(0, np.frexp(z)[1].astype("i4") - 3)
        symbol = np.where(shift == 0, z, (shift << 2) + (z >> shift))
        extras += int(shift.sum())
        strength = np.abs(d)
        prefix = np.pad(np.cumsum(strength, dtype="i8"), (1,0))
        indices = np.arange(len(d))
        recent = prefix[indices] - prefix[np.maximum(0, indices-4)]
        activity = np.searchsorted([9,19,37,70,135,270,540,1080], recent)
        intensity = np.searchsorted([-1050,-900,-500,-200,-60,40,150,350], p)
        rough = np.searchsorted([2,8,24,64], g)
        count += len(d)
        for key,ctx in [
            ("k", k), ("k+past", k*9+activity), ("k+intensity+past",(k*9+intensity)*9+activity),
            ("all",(((stage*11+k)*9+intensity)*5+rough)*9+activity),
        ]:
            h = hist.setdefault(key, np.zeros((8*11*9*5*9,64),dtype="i8") if key=="all" else
                               np.zeros((11*9*9,64),dtype="i8"))
            idx = ctx*64+symbol
            bc = np.bincount(idx)
            h.ravel()[:len(bc)] += bc
    for name, h in hist.items():
        nz = h.sum(axis=1)>0
        v=h[nz].astype(float)
        bits = (v*np.log2(v.sum(axis=1)[:,None]/np.maximum(1,v))).sum()+extras
        print(case,name, int(bits/8), "bytes ideal",len(v),"contexts",count,flush=True)


if __name__ == "__main__":
    for case in ("study_1033", "study_1063"):
        main(case)
