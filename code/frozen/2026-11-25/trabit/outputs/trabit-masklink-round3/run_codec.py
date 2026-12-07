import argparse
from volume_codec import *

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['encode','decode'])
    parser.add_argument('--device',choices=['cuda','cpu'],required=True)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--config',type=Path,default=HERE/'protocol.json')
    parser.add_argument('--expected')
    parser.add_argument('--timing',type=Path)
    args=parser.parse_args()
    pilot.initialize()
    net=Network(args.device)
    cfg=pilot.read_json(args.config)['config'] if args.config.exists() else None
    if cfg and cfg.get('calibrator'): net.load_calibrator(cfg)
    if cfg:
        # Trigger framework initialization on both devices before the codec timer.
        z=np.zeros((16,16),dtype='<i2')
        pos=np.array([[1,1]],dtype='i8')
        net.predict(z,pos,'A',z,8)
        if cfg.get('calibrator'): net.calibrated(np.stack([z]*5),2,pos,0,'A',cfg,None)
        net.seconds=net.m2_seconds=net.calibration_seconds=0.
        net.calls=0
    if args.device=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    if args.mode=='encode':
        src=np.load(args.input,allow_pickle=False)
        if args.expected and args.expected!=pilot.digest(src): raise ValueError('Source checksum mismatch')
        start=perf_counter()
        data=encode(src,net,cfg)
        elapsed=perf_counter()-start
        args.output.write_bytes(data)
    else:
        data=args.input.read_bytes()
        start=perf_counter()
        src=decode(data,net)
        elapsed=perf_counter()-start
        if args.output:
            with args.output.open('wb') as f: np.save(f,src,allow_pickle=False)
    digest=pilot.digest(src)
    if args.expected and args.expected!=digest: raise ValueError('Voxel checksum mismatch')
    row=dict(mode=args.mode,device=args.device,seconds=elapsed,model_seconds=net.seconds,
             m2_seconds=net.m2_seconds,calibration_seconds=net.calibration_seconds,model_calls=net.calls,stream_bytes=len(data),stream_sha256=pilot.digest(data),
             voxel_sha256=digest,voxels=src.size,shape=list(src.shape),dtype=src.dtype.str,
             gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20 if args.device=='cuda' else None)
    if args.timing: pilot.save_json(args.timing,row)
    print(json.dumps(row),flush=True)
if __name__=='__main__':main()
