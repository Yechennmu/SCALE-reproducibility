from search import search
from tuned_codec import HERE,pilot

if __name__=='__main__':
    base=pilot.read_json(HERE/'validation-neighborhood.json')['ranked'][0]['config']
    trials=[]
    for mode in ('history','aligned','deep'):
        for name,kw in [('all',dict(fit_stride=1,iterations=4,ridge=12)),
                        ('coarse',dict(edges=[650,1050,1350],condition=[('zeros',[2])],fit_stride=2,ridge=24)),
                        ('guide',dict(edges=[650,1050,1350],condition=[('zeros',[2]),('guide',[75])],fit_stride=2,ridge=24))]:
            trials.append((f'{mode}-{name}',dict(base,extension=mode,**kw)))
    search(trials,'validation-neighborhood-refine.json')
