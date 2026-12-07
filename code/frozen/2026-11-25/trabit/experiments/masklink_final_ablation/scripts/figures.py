"""Generate editable IEEE-width figures from audited CSV results."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
TABLES=ROOT/'tables'
FIGURES=ROOT/'figures'
WIDTH=7.16
BLUE='#28618D'
TEAL='#007C76'
GRAY='#68747C'
ORANGE='#B6602A'
EDGE='#DCE2E6'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
                     'axes.titlesize':8.5,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.6,'axes.edgecolor':'#4E5A63','xtick.major.width':.6,
                     'ytick.major.width':.6,'svg.fonttype':'none','pdf.fonttype':42,
                     'figure.facecolor':'white','savefig.facecolor':'white'})


def rows(name):
    path=TABLES/name
    if not path.exists():
        return []
    with path.open(encoding='utf-8',newline='') as file:
        return list(csv.DictReader(file))


def save(fig,name):
    for suffix in ['pdf','svg','png']:
        fig.savefig(FIGURES/f'{name}.{suffix}',dpi=240)
    plt.close(fig)


def panel(ax,label,text):
    ax.set_title(f'{label}  {text}',loc='left',fontweight='medium',pad=7)


def forest(ax,records):
    for i,r in enumerate(records):
        val=float(r['weighted_delta_bpv'])
        low=float(r['weighted_ci_lower'])
        high=float(r['weighted_ci_upper'])
        color=TEAL if low>0 else ORANGE if high<0 else GRAY
        ax.hlines(i,low,high,color=color,lw=1.1)
        ax.scatter(val,i,color=color,s=16,zorder=3)
    ax.axvline(0,color=EDGE,lw=1,zorder=0)
    ax.set_yticks(range(len(records)),[r['comparison'].replace(' / ',' → ') if r['kind']=='pair'
                                    else 'Interaction' for r in records])
    ax.invert_yaxis()
    ax.set_xlabel('Paired savings (bits / stored voxel)')


def module_evidence(rates,paired):
    specs=[('A0','MED / Rice'),('A1','+ M2'),('A2','+ Volume fit'),('A3','+ Arithmetic'),
           ('A4','+ Neural correction'),('A5','Statistical-only')]
    if not all((key,0) in rates for key,_ in specs):
        return
    entries=[r for r in paired if r['experiment'] in ('A','B') and int(r['cases'])==10]
    if not entries:
        return
    fig=plt.figure(figsize=(WIDTH,4.55))
    gs=fig.add_gridspec(2,2,width_ratios=[.9,1.3],height_ratios=[1.6,1],
                        left=.20,right=.975,bottom=.11,top=.91,wspace=.72,hspace=.65)
    a=fig.add_subplot(gs[0,0])
    b=fig.add_subplot(gs[0,1])
    for i,(key,text) in enumerate(specs):
        val=float(rates[key,0]['bpv'])
        a.scatter(val,i,s=23,color=TEAL if key=='A4' else GRAY if key=='A5' else BLUE)
    a.set_yticks(range(len(specs)),[n for _,n in specs])
    a.invert_yaxis()
    a.grid(axis='x',color=EDGE,lw=.4)
    a.set_xlabel('Bits / stored voxel')
    panel(a,'(a)','TRABIT physical files')
    forest(b,entries)
    panel(b,'(b)','Paired effects (95% interval)')
    metric=defaultdict(lambda:[0,0.])
    cross=defaultdict(float)
    for row in rows('residual_statistics.csv'):
        if row['stratum']=='all' and row['prediction']=='final':
            count=int(row['n'])
            item=metric[row['config']]
            item[0]+=count
            item[1]+=count*float(row['mae'])
    for row in rows('probability_cross_entropy.csv'):
        cross[row['config']]+=float(row['bits'])
    arms=['A3','B10','B01','A4']
    if all(metric[k][0] and k in cross for k in arms):
        c=fig.add_subplot(gs[1,0])
        d=fig.add_subplot(gs[1,1])
        cols=[GRAY,BLUE,BLUE,TEAL]
        for axis,values,ylabel in [
            (c,[metric[k][1]/metric[k][0] for k in arms],'Final MAE'),
            (d,[cross[k]/metric[k][0] for k in arms],'Model cross-entropy (bits / target)'),
        ]:
            axis.scatter(range(4),values,c=cols,s=17,zorder=3)
            axis.set_xticks(range(4),('B00','B10','B01','B11'))
            axis.grid(axis='y',color=EDGE,lw=.45)
            axis.set_ylabel(ylabel)
        panel(c,'(c)','Intensity prediction')
        panel(d,'(d)','Fine-layer probability cost')
    save(fig,'figure_1_trabit_mechanisms')


def paired_mechanisms(rates,paired):
    ixi=[r for r in paired if r['experiment'] in ('C','G') and int(r['cases'])==12]
    bra=[r for r in paired if r['experiment']=='D' and int(r['cases'])==12]
    if not ixi or not bra:
        return
    fig=plt.figure(figsize=(WIDTH,3.5))
    gs=fig.add_gridspec(2,2,width_ratios=[1.18,1],height_ratios=[.95,1],
                        left=.198,right=.975,bottom=.16,top=.9,wspace=.60,hspace=.86)
    a=fig.add_subplot(gs[:,0])
    b=fig.add_subplot(gs[0,1])
    c=fig.add_subplot(gs[1,1])
    wanted={'C01 / C11':'Volume fit','C20 / C11':'Volume vs global','C-pool / C11':'Grouped vs pooled',
            'C-final-noadapt / C-final':'Fit (final model)','C-final-no-update / C-final':'Updates (final model)',
            'G2 / G3':'Cross-frame counts','G-noscale / G3':'Scale buckets','G-noactivity / G3':'Recent activity'}
    forest(a,[dict(r,comparison=wanted[r['comparison']]) for r in ixi if r['comparison'] in wanted])
    forest(b,bra)
    panel(a,'(a)','IXI adaptation and probability')
    panel(b,'(b)','BraTS support and references')
    for tag,label,color in [('D0','Independent',GRAY),('D3','Joint',TEAL)]:
        points=[(n if n else 4,float(rates[tag,n]['bpv'])) for n in (1,2,3,0)
                if (tag,n) in rates and rates[tag,n]['cases']=='12']
        if points:
            c.plot(*zip(*points),marker='o',ms=3,lw=1,color=color,label=label)
    c.set_xticks([1,2,3,4])
    c.set_xlabel('Sequences')
    c.set_ylabel('Bits / stored voxel')
    handles,labels=c.get_legend_handles_labels()
    if handles:
        c.legend(frameon=False,fontsize=7)
    panel(c,'(c)','BraTS sequence scaling')
    save(fig,'figure_2_adaptation_and_linking')


def capacity_and_transfer(rates):
    transfer=rows('ablation_I_transfer.csv')
    if not transfer or not all((x,0) in rates and rates[x,0]['cases']=='10' for x in ('E0','E1','E2','E3')):
        return
    fig=plt.figure(figsize=(WIDTH,2.55))
    gs=fig.add_gridspec(1,4,width_ratios=[.36,1.35,.96,.96],
                        left=.10,right=.972,bottom=.21,top=.85,wspace=.65)
    a=fig.add_subplot(gs[0,0])
    b=fig.add_subplot(gs[0,1],sharey=a)
    a.scatter(.5,float(rates['E0',0]['bpv']),s=18,color=GRAY)
    a.annotate('A5',(.5,float(rates['E0',0]['bpv'])),xytext=(0,5),textcoords='offset points',ha='center',fontsize=7)
    a.set_xticks([.5],['0'])
    a.set_ylabel('Bits / stored voxel')
    b.set_xscale('log')
    for tag,color in [('E1',BLUE),('E2',TEAL),('E3',ORANGE)]:
        row=rates[tag,0]
        x,y=float(row['parameters']),float(row['bpv'])
        b.scatter(x,y,s=18,color=color)
        b.annotate(tag,(x,y),xytext=(-4,5),textcoords='offset points',ha='right',fontsize=7)
    if ('A6',0) in rates and rates['A6',0]['cases']=='10':
        row=rates['A6',0]
        x,y=float(row['parameters']),float(row['bpv'])
        b.scatter(x,y,s=19,color=TEAL,marker='D')
        b.annotate('A6',(x,y),xytext=(8,-2),textcoords='offset points',fontsize=7)
    for row in rows('trabit_external_capacity.csv'):
        x,y=float(row['parameters']),float(row['bpv'])
        b.scatter(x,y,s=23,edgecolors=GRAY,facecolors='none',marker='s',linewidths=.9)
        b.annotate(row['name'],(x,y),xytext=(-4,4),textcoords='offset points',ha='right',fontsize=7)
    b.tick_params(axis='y',left=False,labelleft=False)
    b.spines['left'].set_visible(False)
    b.set_xlabel('Neural parameters')
    panel(b,'(a)','Matched capacity')
    for i,ds in enumerate(('brats','ixi')):
        ax=fig.add_subplot(gs[0,i+2])
        arm_order=['source','zero','cal3600','cal10800','joint-cal10800']
        relevant={r['config']:float(r['physical_bpv']) for r in transfer if r['dataset']==ds}
        pts=[(j,relevant[k]) for j,k in enumerate(arm_order) if k in relevant]
        ax.plot(*zip(*pts),lw=1,marker='o',ms=3,color=TEAL)
        ax.set_xticks([x[0] for x in pts])
        ax.set_xlabel('Transfer stage')
        panel(ax,('(b)','(c)')[i],('BraTS','IXI')[i])
    save(fig,'figure_3_capacity_and_transfer')


def deployment():
    resources=rows('resource_amortization.csv')
    timing=rows('frozen_device_timing.csv')
    if not resources or not timing:
        return
    fig,(a,b)=plt.subplots(1,2,figsize=(WIDTH,2.35),gridspec_kw={'width_ratios':[1.3,1]})
    fig.subplots_adjust(left=.121,right=.976,bottom=.23,top=.86,wspace=.48)
    colors={'trabit':BLUE,'brats':TEAL,'ixi':ORANGE}
    labels={'trabit':'TRABIT','brats':'BraTS','ixi':'IXI'}
    for ds in colors:
        found=[r for r in resources if r['dataset']==ds]
        actual=[r for r in found if r['actual_prefix']=='True']
        est=[r for r in found if r['actual_prefix']=='False']
        def x_y(seq):
            return [int(r['cases']) for r in seq],[(float(r['weights_and_template_bpv'])-float(r['stream_bpv'])) for r in seq]
        a.loglog(*x_y(actual),color=colors[ds],lw=1.05,marker='o',ms=2.5,label=labels[ds])
        if est:
            a.loglog(*x_y([actual[-1],*est]),color=colors[ds],ls='--',lw=.85)
    a.set_xlabel('Archived subjects')
    a.set_ylabel('Shared-asset surcharge (bpv)')
    a.legend(frameon=False,fontsize=7)
    panel(a,'(a)','Measured and projected amortization')
    values={r['device_mode']:float(r['seconds']) for r in timing}
    for x,dev,col in [(0,'cpu',GRAY),(1,'gpu',BLUE)]:
        for offset,kind,label in [(-.17,'encode','Encode'),(.17,'decode','Decode')]:
            b.bar(x+offset,values[f'{dev}_{kind}'],.3,color=col,alpha=1. if kind=='encode' else .53,
                  label=label if x==0 else '_nolegend_')
    b.set_xticks([0,1],['CPU','GPU'])
    b.set_ylabel('Seconds / volume')
    b.legend(frameon=False,fontsize=7)
    panel(b,'(b)','TRABIT device benchmark')
    save(fig,'figure_4_resources_and_speed')


def neighborhoods_and_probabilities(rates,pairs):
    targets=['F0','F1','F2','F4','A4']
    if any((t,0) not in rates or rates[t,0]['cases']!='10' for t in targets):
        return
    context=[r for r in pairs if r['experiment']=='G' and '/ G3' in r['comparison'] and r['cases']=='12']
    lags=rows('ablation_F_lag_statistics.csv')
    if not lags or len(context)<4:
        return
    fig,axes=plt.subplots(1,3,figsize=(WIDTH,2.55),gridspec_kw={'width_ratios':[1,1,1.28]})
    fig.subplots_adjust(left=.101,right=.978,bottom=.22,top=.86,wspace=.85)
    a,b,c=axes
    a.scatter(range(len(targets)),[float(rates[t,0]['bpv']) for t in targets],s=20,
              c=[BLUE,BLUE,BLUE,BLUE,TEAL])
    a.set_xticks(range(len(targets)),['0','1','2','4','±1/±2'])
    a.set_xlabel('Earlier slices / full')
    a.set_ylabel('Physical bpv')
    panel(a,'(a)','TRABIT causal support')
    for kind,color,label in [('intensity_correlation',TEAL,'Intensity'),('gradient_correlation',GRAY,'Gradient')]:
        data=[[float(r[kind]) for r in lags if r['lag']==str(j) and r['level']=='0' and r[kind]] for j in range(1,5)]
        med=[np.median(v) for v in data]
        lo=[np.percentile(v,25) for v in data]
        hi=[np.percentile(v,75) for v in data]
        b.fill_between(range(1,5),lo,hi,color=color,alpha=.12)
        b.plot(range(1,5),med,color=color,lw=1,marker='o',ms=2.4,label=label)
    b.set_xticks(range(1,5))
    b.set_xlabel('Earlier slice distance')
    b.set_ylabel('Correlation')
    b.legend(frameon=False,fontsize=7)
    panel(b,'(b)','Full-resolution correlation')
    display={'G2 / G3':'Carry counts','G-noscale / G3':'Scale buckets',
             'G-nostructure / G3':'Structure','G-noactivity / G3':'Recent activity'}
    forest(c,[dict(r,comparison=display.get(r['comparison'],r['comparison'])) for r in context])
    c.set_xlabel('Paired savings (bpv)')
    panel(c,'(c)','IXI arithmetic contexts')
    save(fig,'figure_5_neighborhood_and_context')


if __name__=='__main__':
    rates={(r['config'],int(r['sequences'])):r for r in rows('all_physical_rates.csv')}
    pairs=rows('paired_bootstrap.csv')
    module_evidence(rates,pairs)
    paired_mechanisms(rates,pairs)
    capacity_and_transfer(rates)
    deployment()
    neighborhoods_and_probabilities(rates,pairs)
