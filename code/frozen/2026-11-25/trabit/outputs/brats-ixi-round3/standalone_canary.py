"""Exercise both independent IXI predictors on validation data of known geometry."""
from eval_case import *
from concurrent.futures import ProcessPoolExecutor

def action(args):
    case,arm,device,operation,source_device=args
    records={}
    for mode in MODES['ixi']:
        n,cfg=model_identity('ixi',arm,mode,True,device,{})
        folder=WORK/'standalone-canary'/case
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/(mode+'-'+source_device+'.stream')
        if operation=='encode':
            a=load_volume('ixi',case,mode)
            b,_,_=encode(a,n,cfg,'ixi',mode,True);atomic_bytes(path,b)
        else:
            b=path.read_bytes()
            a,_=decode(b,n,cfg)
        records[mode]=dict(hash=digest(a),shape=list(a.shape),dtype=a.dtype.str,stream=digest(b))
    return records
def check(ds,case,arm):
    proof={}
    for ed,dd in [('cuda','cpu'),('cpu','cuda')]:
        with ProcessPoolExecutor(1,initializer=initialize) as enc:
            original=enc.submit(action,(case,arm,ed,'encode',ed)).result()
        with ProcessPoolExecutor(1,initializer=initialize) as dec:
            reconstructed=dec.submit(action,(case,arm,dd,'decode',ed)).result()
        if original!=reconstructed:raise ValueError('Standalone validation mismatch')
        proof[ed+'-'+dd]=original
    save(HERE/'standalone-canary.json',dict(case=case,arm=arm,records=proof))
