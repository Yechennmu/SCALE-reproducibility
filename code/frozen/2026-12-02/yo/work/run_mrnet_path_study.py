from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

WORK=Path(__file__).resolve().parent
OUT=WORK.parent/"outputs/mrnet-path-study"
DIR=WORK/"mrnet-path-study"
DEV=["0017","0685"]
CHECK=["0501","0282","0086","0578","0481","0116"]


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")


def run(case):
    folder=DIR/case
    folder.mkdir(exist_ok=True,parents=True)
    for action in ["encode","verify"]:
        with (folder/(action+".log")).open("w",encoding="utf8") as f:
            subprocess.run([sys.executable,"-u",str(WORK/"mrnet_path_study.py"),action,case],
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    return json.loads((OUT/(case+".json")).read_text())


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=dict(dev=DEV,check=CHECK,scope="Single finest in-plane level, entire MRNet Coronal uint8 volumes",
                  fixed_routes=["isotropic","rows","columns"],group_count=3,coefficient_groups=36,
                  choose_fixed="Minimum pooled physical bytes on the two development cases; freeze before six-case evaluation.",
                  choose_implicit="Interpolate all three paths on the decoded anchor sampled every third slice. Minimize an integer folded-error bit-length sum. Ties follow fixed_routes.",
                  choose_search="Encode three candidates with common anchor and prior. Choose smallest and signal one extra byte. Ties follow fixed_routes.",
                  source_sha256=sha256((WORK/"mrnet_path_study.py").read_bytes()).hexdigest())
    write(OUT/"protocol.json",protocol)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(run,DEV))
        totals={r:sum(row["proofs"][r]["bytes"] for row in results) for r in protocol["fixed_routes"]}
        chosen=min(totals,key=totals.get)
        write(OUT/"fixed-selection.json",dict(dev_bytes=totals,fixed=chosen))
        print("Frozen fixed route",chosen,totals,flush=True)
        for row in pool.map(run,CHECK): print("Verified check case",row["case"],flush=True)


if __name__=="__main__": main()
