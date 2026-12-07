"""Build reproducible native-grid MRI patches from training and validation subjects."""
from concurrent.futures import ThreadPoolExecutor
from data import *

def one(arg):
    item,count=arg
    dataset,case,mode=item
    a=proxy(load_volume(*item))
    rng=np.random.default_rng(int(digest((':'.join(item)+':42').encode())[:16],16))
    sz=40
    blocks=np.zeros((count,5,sz,sz),dtype='<i2')
    levs=rng.choice(4,size=count,p=[.73,.20,.055,.015])
    coords=np.argwhere(a[::5,::6,::6]!=0)
    if not len(coords):raise ValueError(f'No foreground for {item}')
    for j,lev in enumerate(levs):
        stride=1<<int(lev)
        center=coords[rng.integers(len(coords))]*[5,6,6]
        z=int(np.clip(center[0]+rng.integers(-2,3),0,len(a)-1))
        h,w=a[:,::stride,::stride].shape[1:]
        y,x=(np.clip(center[1:]//stride-rng.integers(8,32,size=2),0,np.maximum(0,np.array([h,w])-sz))//2)*2
        tile=a[max(z-2,0):min(z+3,len(a)),y*stride:(y+sz)*stride:stride,x*stride:(x+sz)*stride:stride]
        k=max(0,2-z)
        blocks[j,k:k+len(tile),:tile.shape[1],:tile.shape[2]]=tile
    return blocks,levs

def build(dataset,partition):
    records=jobs(dataset,partition)
    count=(16 if dataset=='brats' else 48) if partition=='train' else 4
    prefix=WORK/(dataset+'-'+partition)
    result=prefix.with_suffix('.json')
    if result.exists():return
    x=np.lib.format.open_memmap(prefix.with_suffix('.npy'),'w+',dtype='<i2',shape=(len(records)*count,5,40,40))
    lev=np.empty(len(x),'u1')
    # Bounded batches prevent ordered map from retaining many completed volumes.
    with ThreadPoolExecutor(6) as pool:
        for begin in range(0,len(records),96):
            chunk=records[begin:begin+96]
            for n,(blocks,levels) in enumerate(pool.map(one,[(r,count) for r in chunk]),begin):
                x[n*count:(n+1)*count]=blocks
                lev[n*count:(n+1)*count]=levels
            print(dataset,partition,min(begin+96,len(records)),len(records),flush=True)
    x.flush()
    np.save(str(prefix)+'-levels.npy',lev)
    save(result,dict(records=records,patches_per_volume=count,seed=42,patches=len(x),code=digest(Path(__file__).read_bytes())))
if __name__=='__main__':
    import sys
    for ds in sys.argv[1:]:
        for part in ['validation','train']:build(ds,part)
