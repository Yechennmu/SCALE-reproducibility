"""Build the parameterized copy of the original IXI binary range coder using MSVC x64."""
from pathlib import Path
import os
import subprocess

here = Path(__file__).resolve().parent
build = here.parents[1]/'work/trabit-masklink-tuning/build'
build.mkdir(exist_ok=True)
src = (here.parent/'trabit-masklink/ixi_entropy_opt.c').read_text()
def replace(old, new):
    global src
    if src.count(old) != 1:
        raise ValueError(f'Expected exactly one source fragment: {old}')
    src = src.replace(old,new)
replace('#define LEVEL2 8','#define LEVEL2 32')
replace('#define LEVEL3 16','#define LEVEL3 32')
replace('Count global[EVENTS];', '''int history, strength, mag_step, scale_weight, activity_bins, smooth;
    Count global[EVENTS];''')
replace('API void *model_new(void) { return calloc(1, sizeof(Model)); }','''API void *model_new(int history, int strength, int mag_step, int scale_weight, int bins, int smooth) {
    if (history<2 || history>32000 || strength<1 || strength>4096 || mag_step<1 || mag_step>32 ||
        scale_weight<0 || scale_weight>32 || bins<1 || bins>8 || smooth<1 || smooth>12) return NULL;
    Model *m = calloc(1, sizeof(Model));
    if (m) {
        m->history=history; m->strength=strength; m->mag_step=mag_step;
        m->scale_weight=scale_weight; m->activity_bins=bins; m->smooth=smooth;
    }
    return m;
}''')
replace('static void update(Count *c, int bit)', 'static void update(Count *c, int bit, int history)')
replace('c->total >= 511','c->total >= history')
replace('Count *a, *b, *c, *d;', 'Model *m; Count *a, *b, *c, *d;')
replace('), 20), 32)', '), 20), ctx->m->strength)')
replace('update(a, value); update(b, value); update(c, value); update(d, value);',
'''update(a, value,ctx->m->history); update(b, value,ctx->m->history);
    update(c, value,ctx->m->history); update(d, value,ctx->m->history);''')
a = src.index('int mag=abs_p')
b = src.index('if (event(',a)
src = src[:a]+'''unsigned v=abs_p+1;
        int power=log2_floor(v);
        int mag=16+(power-10)*m->mag_step + ((v-(1u<<power))*m->mag_step >> power)
                    -(s-6)*m->scale_weight;
        if (mag<0) mag=0;
        if (mag>=LEVEL2) mag=LEVEL2-1;
        int activity_group=0;
        for (int j=1;j<m->activity_bins;++j) {
            int threshold = (64*j*j)/(m->activity_bins*m->activity_bins);
            if (activity>=threshold) ++activity_group;
        }
        int detail=(features[i]/2)*m->activity_bins+activity_group;
        if (detail>=LEVEL3) return -3;
        Context ctx={m,m->global,m->scale[s],m->near[s][mag],m->detail[s][mag][detail]};
        '''+src[b:]
replace('activity=(3*activity+(norm<128?norm:128)+2)>>2;',
        'activity=(((1<<m->smooth)-1)*activity+(norm<128?norm:128)+(1<<(m->smooth-1)))>>m->smooth;')
(build/'range.c').write_text(src,encoding='ascii')
bat = Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
command = f'call "{bat}" && cl /nologo /O2 /MT /LD range.c /link /OUT:"{here / "range.dll"}" /IMPLIB:range.lib'
(build/'compile.cmd').write_text('@echo off\n'+command+'\n')
subprocess.run(['cmd','/c','compile.cmd'],cwd=build,check=True)
