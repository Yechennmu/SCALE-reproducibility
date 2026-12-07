from search import search, ent, robust
from tuned_codec import HERE, pilot

if __name__=='__main__':
    candidates = pilot.read_json(HERE/'validation-finalists.json')['ranked']
    core=min((r for r in candidates if 'entropy' in r['config']),key=lambda r:r['bpv'])['config']
    trials=[]
    for ext in ('compact','first','full'):
        for label,kw in [('simple',dict(edges=[650,1050,1350],condition=[('zeros',[2])],ridge=12)),
                         ('group',dict(edges=[550,950,1250],condition=[('zeros',[2]),('guide',[80,275])],ridge=14)),
                         ('regular',dict(edges=[650,1050,1350],condition=[('zeros',[2]),('spread',[150,600])],ridge=48))]:
            trials.append((ext+'-'+label,dict(core,extension=ext,fit_stride=2,iterations=3,**kw)))
    search(trials,'validation-neighborhood.json')
