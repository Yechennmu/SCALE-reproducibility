"""Build measurement hooks into the frozen range coder and add the E2 histogram coder."""
from pathlib import Path
import os
import subprocess
import sys

from capture_entropy import RELEASE_ROOT, STATE, OUT, a6

SOURCE = RELEASE_ROOT / "work/trabit-masklink-tuning/build/range.c"
BUILD = STATE / "native"
DLL = BUILD / "entropy_audit.dll"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one source hook: {old}")
    return source.replace(old, new)


def build(by_index=False):
    workspace = BUILD/"by-index" if by_index else BUILD
    target = workspace/DLL.name
    workspace.mkdir(parents=True, exist_ok=True)
    text = SOURCE.read_text(encoding="ascii")
    edit = lambda old, new: replace_once(text, old, new)
    text = edit("#include <limits.h>", "#include <limits.h>\n#include <math.h>")
    text = edit("Count global[EVENTS];", """int measure, raw_k, collecting, occupancy;
    double part[4], event_bits[4], event_counts[4], index_bits[11], index_counts[11], tails[2];
    uint32_t visits[BASES][LEVEL2][LEVEL3];
    Count global[EVENTS];""")
    text = edit("API int model_bytes(void)", """API void audit_set(Model *m) { m->measure=1; }
API void audit_read(Model *m, double *out) {
    for(int i=0;i<4;i++){out[i]=m->event_bits[i];out[4+i]=m->event_counts[i];}
    for(int i=0;i<11;i++){out[8+i]=m->index_bits[i];out[19+i]=m->index_counts[i];}
    out[30]=m->tails[0];out[31]=m->tails[1];
}
API void occupancy_read(Model *m, uint32_t *out) {
    for(int s=0;s<BASES;s++) for(int p=0;p<LEVEL2;p++) for(int d=0;d<LEVEL3;d++)
        *out++=m->visits[s][p][d];
}
API int model_bytes(void)""")
    text = edit("update(a, value,ctx->m->history); update(b, value,ctx->m->history);", """if(ctx->m->measure){
        int group=eid==0 ? 0 : eid==1 ? 1 : eid<24 ? 2 : 3;
        double bits=-log2((value ? PROB-prob : prob)/(double)PROB);
        ctx->m->part[group] += bits;
        ctx->m->event_bits[group] += bits;
        ctx->m->event_counts[group] += 1.;
    }
    update(a, value,ctx->m->history); update(b, value,ctx->m->history);""")
    text = edit("if (event(&r,&ctx,0,y==0)) y=0;", """if(m->measure) {
            ++m->visits[s][mag][detail];
            for(int j=0;j<4;j++)m->part[j]=0.;
        }
        int symbol_exponent=0;
        if (event(&r,&ctx,0,y==0)) y=0;""")
    text = edit("exponent=prefix-16;", "exponent=prefix-16;\n            symbol_exponent=exponent;")
    text = edit("int e=y-p;", """if(m->measure) {
            double bits=m->part[0]+m->part[1]+m->part[2]+m->part[3];
            m->index_counts[s] += 1.;
            m->index_bits[s] += bits;
            if(symbol_exponent>=8) {
                m->tails[0]+=1.;
                m->tails[1]+=m->part[2]+m->part[3];
            }
        }
        int e=y-p;""")
    if by_index:
        text = edit("double part[4],", "double emitted[11];\n    double part[4],")
        text = edit("out[30]=m->tails[0];out[31]=m->tails[1];",
                    "out[30]=m->tails[0];out[31]=m->tails[1];\n    for(int i=0;i<11;i++)out[32+i]=m->emitted[i];")
        text = edit("int symbol_exponent=0;", "int symbol_exponent=0;\n        int before_byte=r.pos;")
        text = edit("m->index_bits[s] += bits;", "m->index_bits[s] += bits;\n            m->emitted[s] += r.pos-before_byte;")
    extra = Path(__file__).with_name("adaptive_histogram.c")
    if extra.exists():
        text += "\n" + extra.read_text(encoding="ascii")
    (workspace / "entropy_audit.c").write_text(text, encoding="ascii")
    vcvars = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat"
    cmd = workspace / "compile.cmd"
    cmd.write_text(f'@echo off\ncall "{vcvars}"\nif errorlevel 1 exit /b %errorlevel%\n'
                   f'cl /nologo /O2 /MT /LD entropy_audit.c /link /OUT:"{target}"\n', encoding="ascii")
    subprocess.run(["cmd.exe", "/c", str(cmd)], cwd=workspace, check=True)
    name="native-emission-build.json" if by_index else "native-build.json"
    a6.write(OUT/name, {"base_c_sha256":a6.digest(SOURCE),
              "modified_c_sha256":a6.digest(workspace/"entropy_audit.c"), "dll_sha256":a6.digest(target), "dll_bytes":target.stat().st_size})


if __name__ == "__main__":
    build("--by-index" in sys.argv)

