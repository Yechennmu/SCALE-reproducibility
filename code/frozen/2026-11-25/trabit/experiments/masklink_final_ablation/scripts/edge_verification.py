"""Exercise legal boundary data and exactness using a fresh decode process."""
from tempfile import TemporaryDirectory

from run_study import *


def exercise():
    initialize_process()
    cfg=config('ixi',m2=False,intensity=False,scale=False)
    shape=(6,34,38)
    a=np.zeros(shape,dtype='<i2')
    b=np.zeros_like(a)
    a[0,1:8,1:8]=-128
    a[0,1,1]=32767
    a[0,2,1]=-32768
    a[3,8:17,9:19]=754
    b[0,4:10,2:8]=-32768
    b[-1,17:25,10:22]=32767
    cases=[
        ('empty_volume',a*0,a!=a,cfg),
        ('negative_int16_limits_empty_and_first_slices',a,a!=0,cfg),
        ('support_with_zero_targets',a,(a!=0)|(b!=0),cfg),
        ('rice_limits',b,b!=0,dict(cfg,entropy='rice')),
    ]
    results=[]
    with TemporaryDirectory(dir=STUDY/'caches') as temp:
        tmp=Path(temp)
        with ProcessPoolExecutor(1,initializer=initialize_process) as separate:
            for name,vol,support,settings in cases:
                net=Predictor(settings,'T2','cpu',{},support)
                stream,_,_,_=encode(vol,net,'T2',observe=False)
                target=tmp/(name+'.stream')
                target.write_bytes(stream)
                proof,_=separate.submit(decode_paths,[str(target)],'cpu',tmp).result()
                row=proof[0]
                assert row['sha256']==sha_bytes(vol) and row['shape']==list(vol.shape) and row['dtype']==vol.dtype.str
                results.append(dict(case=name,exact=True,bytes=len(stream),sha256=row['sha256']))
    make_template=STUDY/'checkpoints/trabit-mask.packbits'
    if make_template.exists():
        net=Predictor(config('trabit',m2=False,intensity=False,scale=False),'T1','cpu',{},None)
        a=np.zeros(net.mask.shape,'<i2')
        missing=np.argwhere(~net.mask)
        if len(missing):
            a[tuple(missing[0])]=1
            try:
                extract(a,net)
            except ValueError as error:
                assert 'Support omits' in str(error)
                results.append(dict(case='template_mismatch',rejected=True))
            else:
                raise AssertionError('Missing support should have been rejected')
    write(STUDY/'results/codec_edge_cases.json',results)
    print(results,flush=True)


if __name__=='__main__':
    exercise()
