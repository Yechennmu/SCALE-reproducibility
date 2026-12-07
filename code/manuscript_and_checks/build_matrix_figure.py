from pathlib import Path
import sys,json,csv,base64,shutil
ROOT=Path(r'C:\Users\chenye\Documents\Codex\2026-12-05\wo')
sys.path.insert(0,str(ROOT/'work/plotdeps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image
from lxml import etree

OUT=ROOT/'outputs/SCALE_Matrix_Update_assets';OUT.mkdir(exist_ok=True)
J=json.loads((ROOT/'work/results_snapshot.json').read_text(encoding='utf-8'))
old=ROOT/'work/minimal/image10.png'
shutil.copy2(old,OUT/'Figure4_original_ab.png')
order=['brats','ixi','msd-task01'];keys=['dense_off','shared_off','dense_on','shared_on']
rates=np.array([[J['ablation'][ds]['bpv'][key] for ds in order] for key in keys])
delta=rates-rates[-1]
assert np.all(delta>=0)
plt.rcParams.update({'font.family':'Arial','font.size':9.5,'axes.titlesize':10,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.65})
fig=plt.figure(figsize=(7.1,2.0),facecolor='white')
ax=fig.add_axes([.27,.22,.54,.60])
cmap=LinearSegmentedColormap.from_list('SCALE_cream_rose',['#F5F0EB','#AD7C8C'])
im=ax.imshow(delta,cmap=cmap,vmin=0,vmax=.17,aspect='auto',interpolation='nearest')
ax.set_xticks(range(3),['BraTS (12)','IXI (6)','MSD (12)'])
ax.set_yticks(range(4),['Neither','Support only','Correction only','Both'])
ax.tick_params(length=0,pad=5)
for s in ax.spines.values():s.set_visible(False)
ax.set_xticks(np.arange(-.5,3,.5)[::2],minor=True)
ax.set_yticks(np.arange(-.5,4,1),minor=True)
ax.grid(which='minor',color='white',lw=1.0);ax.tick_params(which='minor',length=0)
for i in range(4):
 for k in range(3):ax.text(k,i,f'{delta[i,k]:.5f}',ha='center',va='center',fontsize=9.5,color='black')
fig.text(.07,.94,'(c) Case-level coding ablation',ha='left',va='top',fontsize=10)
cax=fig.add_axes([.865,.22,.018,.60]);cb=fig.colorbar(im,cax=cax,ticks=[0,.08,.16]);cb.ax.tick_params(labelsize=8.5,length=2)
cb.set_label('Rate increase (bpv)',fontsize=9,labelpad=6);cb.outline.set_visible(False)
for ext in ['png','svg','pdf']:
 fig.savefig(OUT/f'Figure4_panel_c.{ext}',dpi=600,facecolor='white')
plt.close(fig)
a=Image.open(old).convert('RGB');c=Image.open(OUT/'Figure4_panel_c.png').convert('RGB')
assert a.width==c.width==4260,(a.size,c.size)
full=Image.new('RGB',(a.width,a.height+c.height),'white');full.paste(a,(0,0));full.paste(c,(0,a.height));full.save(OUT/'Figure4_updated.png',dpi=(600,600))
assert full.crop((0,0,a.width,a.height)).tobytes()==a.tobytes()
SVG='http://www.w3.org/2000/svg';XL='http://www.w3.org/1999/xlink';w=7.1*72;ah=a.height/a.width*w;ch=c.height/c.width*w
root=etree.Element('{'+SVG+'}svg',nsmap={None:SVG,'xlink':XL},width=f'{w}pt',height=f'{ah+ch}pt',viewBox=f'0 0 {w} {ah+ch}')
image=etree.SubElement(root,'{'+SVG+'}image',x='0',y='0',width=str(w),height=str(ah))
image.set('{'+XL+'}href','data:image/png;base64,'+base64.b64encode(old.read_bytes()).decode('ascii'))
panel=etree.fromstring((OUT/'Figure4_panel_c.svg').read_bytes());panel.set('x','0');panel.set('y',str(ah));panel.set('width',str(w));panel.set('height',str(ch));root.append(panel)
(OUT/'Figure4_updated.svg').write_bytes(etree.tostring(root,xml_declaration=True,encoding='utf-8'))
rows=[]
for i,key in enumerate(keys):
 for k,ds in enumerate(order):rows.append({'configuration':key,'dataset':ds,'volumes':J['ablation'][ds]['volumes_verified'],'bpv':float(rates[i,k]),'delta_bpv_vs_both':float(delta[i,k])})
with (OUT/'Figure4_panel_c_data.csv').open('w',encoding='utf-8-sig',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
(OUT/'figure_revision_brief.json').write_text(json.dumps({'purpose':'Add the complete shared-support by cross-contrast ablation matrix while retaining original core-ablation panels.','architecture':'Original panels a,b retained pixel-for-pixel above a new annotated heatmap c.','alternatives_rejected':['Replacing original b would discard validated case-level evidence.','A separate new figure duplicates layout and increases the number of figures.'],'original_panel_pixels_unchanged':True,'palette':['#F5F0EB','#AD7C8C'],'placed_width_inches':6.5,'new_panel_font_pt_at_source':9.5,'new_panel_font_pt_at_placement':9.5*6.5/7.1,'source_snapshot':J['snapshot_beijing'],'uncertainty':'Descriptive pooled rates on a fixed nine-case panel; no confidence intervals are inferred.'},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'png':str(OUT/'Figure4_updated.png'),'size':full.size,'svg':str(OUT/'Figure4_updated.svg'),'matrix_delta':delta.tolist()},ensure_ascii=False))
