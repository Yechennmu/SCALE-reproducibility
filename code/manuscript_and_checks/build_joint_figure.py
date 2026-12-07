from pathlib import Path
from PIL import Image
import sys, base64, io
HERE=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[2]
if (ROOT/'work/plotdeps').exists():sys.path.insert(0,str(ROOT/'work/plotdeps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
if (HERE/'Figure1_original_ab.png').exists():
    OUT=HERE;SOURCE=HERE/'Figure1_original_ab.png'
else:
    OUT=ROOT/'outputs/SCALE_Integrated_assets';OUT.mkdir(exist_ok=True)
    SOURCE=ROOT/'work/minimal/image8.png'
original=Image.open(SOURCE).convert('RGB')
W,H=original.size
PANEL_H=700
plt.rcParams.update({'font.family':'Arial','svg.fonttype':'none'})
fig=plt.figure(figsize=(W/600,PANEL_H/600),dpi=600,facecolor='white')
ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,W);ax.set_ylim(PANEL_H,0);ax.axis('off')
rose='#AD7C8C';cream='#F5F0EB';ink='black'
ax.plot([95,W-95],[25,25],color='black',lw=.7)
def text(x,y,s,px=77,ha='center',weight='normal'):
    ax.text(x,y,s,ha=ha,va='center',fontsize=px*72/600,color=ink,weight=weight,linespacing=1.12)
text(95,125,'(c) Cross-sequence joint coding',98,ha='left')
def box(x,y,ww,hh,label,fc=cream):
    ax.add_patch(FancyBboxPatch((x,y),ww,hh,boxstyle='round,pad=0,rounding_size=12',lw=.9,facecolor=fc,edgecolor='black'))
    text(x+ww/2,y+hh/2,label,77)
def arrow(points,color='black',dash=False):
    for i in range(len(points)-2):
        ax.plot([points[i][0],points[i+1][0]],[points[i][1],points[i+1][1]],color=color,lw=.85,ls='--' if dash else '-')
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=7,lw=.85,color=color,linestyle='--' if dash else '-'))
box(105,215,705,180,'Aligned\nsequences',cream)
box(1005,215,760,180,'Shared union\nsupport',cream)
box(1990,215,1090,180,'Fixed-order SCALE\nsequence coding',cream)
box(3300,215,850,180,'Case\ncontainer',rose)
for a,b in [(810,1005),(1765,1990),(3080,3300)]:arrow([(a,305),(b,305)])
box(1940,510,1190,165,'Earlier-sequence residuals',cream)
box(1070,510,650,165,'Fixed-point\ncorrection',cream)
arrow([(2540,395),(2540,510)])
arrow([(1940,592),(1720,592)])
arrow([(1395,510),(1395,450),(2155,450),(2155,395)])
text(3715,480,'Shorter base /\ncorrected payload',72)
text(625,592,'Decoded sequences\nprovide causal context',72)
fig.savefig(OUT/'Figure1_panel_c.png',dpi=600)
fig.savefig(OUT/'Figure1_panel_c.svg',dpi=600)
plt.close(fig)
panel=Image.open(OUT/'Figure1_panel_c.png').convert('RGB')
assert panel.size==(W,PANEL_H),panel.size
combined=Image.new('RGB',(W,H+PANEL_H),'white');combined.paste(original,(0,0));combined.paste(panel,(0,H))
assert combined.crop((0,0,W,H)).tobytes()==original.tobytes()
combined.save(OUT/'Figure1_updated.png',dpi=(600,600))
original.save(OUT/'Figure1_original_ab.png',dpi=(600,600))
panel_svg=(OUT/'Figure1_panel_c.svg').read_text(encoding='utf-8')
start=panel_svg.index('<svg');svg=panel_svg[start:]
# SVG dimensions are points; scale the vector addition to the preserved raster coordinate system.
import re
inner=svg[svg.index('>')+1:svg.rindex('</svg>')]
enc=base64.b64encode(SOURCE.read_bytes()).decode()
result=f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="6.5in" height="{6.5*(H+PANEL_H)/W:.6f}in" viewBox="0 0 {W} {H+PANEL_H}"><image x="0" y="0" width="{W}" height="{H}" xlink:href="data:image/png;base64,{enc}"/><g transform="translate(0,{H}) scale({600/72})">{inner}</g></svg>'
(OUT/'Figure1_updated.svg').write_text(result,encoding='utf-8')
print({'size':combined.size,'old_panels_preserved_pixel_for_pixel':True,'network_architecture_preserved':True})
