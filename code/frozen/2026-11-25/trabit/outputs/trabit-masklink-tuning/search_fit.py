from search import search, robust
from tuned_codec import HERE, pilot

if __name__=='__main__':
    best=pilot.read_json(HERE/'validation-groups.json')['ranked'][0]['config']
    trials=[]
    for name, edges in [('3',[550,1100]),('7',list(range(400,1500,192))),('13',robust['edges'])]:
        for floor,spread,huber,it in [(16,.12,2,3),(24,.06,3,1),(32,.02,6,1),(12,.1,1,5)]:
            label=f'original-range-{name}-{floor}-{it}'
            trials.append((label,dict(robust,edges=edges,floor=floor,spread=spread,huber=huber,iterations=it)))
    for name, over in [('relax',dict(floor=24,spread=.06,huber=2,iterations=4)),
                       ('flat',dict(floor=32,spread=.02,huber=1,iterations=4)),
                       ('narrow',dict(floor=8,spread=.1,huber=1,iterations=5)),
                       ('bins',dict(edges=list(range(380,1500,112))))]:
        trials.append((name,dict(best,**over)))
    search(trials,'validation-finalists.json')
