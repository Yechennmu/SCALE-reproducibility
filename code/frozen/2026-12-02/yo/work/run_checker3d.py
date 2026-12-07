"""Run all predeclared arms on the six existing MRNet training-domain cases."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import sys

WORK=Path(__file__).resolve().parent
OUT=WORK.parent/"outputs/mrnet-checker3d"
CASES=["0501","0282","0086","0578","0481","0116"]


def run(case):
    folder=WORK/"mrnet-checker3d"/case
    folder.mkdir(exist_ok=True,parents=True)
    for op in ["encode","verify"]:
        with (folder/(op+".log")).open("w",encoding="utf8") as f:
            subprocess.run([sys.executable,"-u",str(WORK/"mrnet_checker3d.py"),op,case],
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    return case


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=dict(cases=CASES,scope="Finest in-plane level of MRNet Coronal, fixed even-even A6 anchors.",
        rules=["E0 fixed/slice","E1 alternating/slice","E2 fixed/phase","E3 alternating/phase",
               "E4 alternating/phase with a registered Z detail predictor for B only"],
        signal="Preset indicated by common one-byte experiment version/mode field, no per-volume path search.",
        primary_contrasts=["E1-E0","E3-E2","E2-E0","E3-E1","E4-E3"],
        source_sha256=sha256((WORK/"mrnet_checker3d.py").read_bytes()).hexdigest())
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf8")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run,case) for case in CASES]
        for f in as_completed(futures): print("independent decode complete",f.result(),flush=True)
