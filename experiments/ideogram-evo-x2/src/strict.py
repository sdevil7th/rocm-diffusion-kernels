"""Serial generation, BF16 weights, 12 full steps. Fresh noise for each request."""
import argparse
import inspect
import json
import os
from pathlib import Path
import statistics
import time
import importlib.metadata as md

import torch
from PIL import Image
from core import R, model, inputs, bench, order, cases, save
from optimized import Optimized
from diffusers import Ideogram46Pipeline, Ideogram46Transformer2DModel
from diffusers.utils.torch_utils import randn_tensor

def read(p):
    return json.loads(p.read_text())

def atomic(dst,x):
    tmp=dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2))
    tmp.replace(dst)

def verify_stack():
    record=read(R/'stack.json')
    assert bench.REVISION==record['revision']
    assert torch.cuda.device_count()==1
    gpu=torch.cuda.get_device_properties(0)
    assert gpu.gcnArchName.startswith(record['arch'])
    for k,v in record['software'].items():
        assert md.version(k)==v,(k,v,md.version(k))
    for cls in (Ideogram46Pipeline,Ideogram46Transformer2DModel):
        assert bench.digest(Path(inspect.getfile(cls)).read_bytes())==record['source'][cls.__name__]
    for key in order:
        kw,new=inputs(key)
        noise=randn_tensor((kw['num_images_per_prompt'],4096,128),device=torch.device('cuda'),dtype=torch.float32,generator=new())
        assert bench.digest(noise.cpu().numpy().tobytes())==record['workloads'][key]['noise_sha256']
        del noise
        assert kw==record['workloads'][key]['kw']
        assert kw['num_inference_steps']==12 and kw['guidance_scale']==1
        assert cases[key][0]==record['workloads'][key]['seed']
        row=read(R/'base'/(key+'.json'))
        for j,h in enumerate(row['hashes']):
            with Image.open(R/'base'/f'{key}{j}.png') as im:
                assert bench.digest(im.tobytes())==h
    assert len(order)==10 and sum(inputs(key)[0]['num_images_per_prompt'] for key in order)==11
    print('GPU',gpu.name,gpu.gcnArchName,torch.version.hip,time.ctime())

def install(pipe,prec):
    assert len(pipe.transformer.layers)==34 and 0<=prec<=12
    for name in ('text_encoder','vae','transformer'):
        component=getattr(pipe,name)
        dt={str(p.dtype) for p in component.parameters()}
        print('MODEL',name,dt)
        assert dt<={'torch.bfloat16','torch.float32'} and 'torch.bfloat16' in dt
    for block in pipe.transformer.layers:
        assert all(p.dtype==torch.bfloat16 for p in block.parameters())
    obj=Optimized(pipe)
    obj.set(clean=prec,careful=True,matrix=True,blas='cublaslt',attn='aot')
    assert obj.plans is False
    return obj

class Visits:
    """Installed for qualification only. No instrumentation on the final timed calls."""
    def __init__(self,pipe):
        self.seq=[]
        self.handles=[]
        def check(j):
            def hook(m,a,k,out):
                assert out.dtype==torch.bfloat16
                self.seq.append(j)
            return hook
        for j,b in enumerate(pipe.transformer.layers):
            self.handles.append(b.register_forward_hook(check(j),with_kwargs=True))
    def check(self):
        assert self.seq==list(range(34))*12,(len(self.seq),self.seq[:40])
        self.seq.clear()

def call(obj,c):
    kw,new=inputs(c)
    rng=new()
    with obj.inference():
        torch.cuda.synchronize()
        start=time.perf_counter()
        images=obj.pipe(**kw,generator=rng).images
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
    assert obj.index==12 and len(images)==kw['num_images_per_prompt']
    return images,elapsed

def setup(obj):
    return dict(timesteps=12,counts=[34]*12,precise=obj.clean,fast=12-obj.clean,
                matrix=obj.settings,dtype='bfloat16',fresh_noise=True,stages='uncached')

@torch.inference_mode()
def qualify(precisions):
    src=model()
    audit=Visits(src)
    for i,prec in enumerate(precisions):
        if not i:opt=install(src,prec)
        else:opt.set(clean=prec,careful=True,matrix=True,blas='cublaslt',attn='aot')
        tag=f'bf16_{prec}'
        passed=True
        for c in ['glass','market','main','pair','poster','neon','fox','lake','cats','portrait']:
            dest=R/tag/f'{c}.json'
            if dest.exists():
                row=read(dest)
                assert row['setup']==setup(opt)
                ok=all(m['passed'] for m in row['metrics'])
            else:
                print('CHECK',tag,c,time.ctime())
                ims,t=call(opt,c)
                audit.check()
                ok=save(tag,c,ims,t,setup=setup(opt))
                del ims
            if not ok:
                passed=False
                break
        if passed:
            rows=[read(R/tag/f'{c}.json') for c in order]
            metrics=[m for r in rows for m in r['metrics']]
            assert len(metrics)==11 and all(m['passed'] for m in metrics)
            summary=dict(tag=tag,n=len(metrics),exact=sum(m['exact'] for m in metrics),
                         maximum_mae=max(m['mae'] for m in metrics),minimum_ssim=min(m['ssim']for m in metrics),
                         min_psnr=min([m['psnr_db'] for m in metrics if m['psnr_db'] is not None],default=None),setup=setup(opt))
            atomic(R/'strict-winner.json',summary)
            print('WIN',summary,time.ctime())
            return
    raise RuntimeError('no passing candidate')

@torch.inference_mode()
def timed(c):
    result=read(R/'strict-winner.json')
    tag=result['tag']
    out=R/f'timed-{tag}-{c}.json'
    if out.exists():return
    row=read(R/tag/f'{c}.json')
    start=time.perf_counter()
    obj=install(model(),result['setup']['precise'])
    assert setup(obj)==result['setup']==row['setup']
    torch.cuda.synchronize()
    init=time.perf_counter()-start
    times=[]
    for j in range(15):
        if j==5:torch.cuda.reset_peak_memory_stats()
        ims,t=call(obj,c)
        h=[bench.digest(x.tobytes()) for x in ims]
        assert h==row['hashes'],(h,row['hashes'])
        times.append(t)
        print('CALL',tag,c,j,round(t,4),time.ctime())
        z=times[5:]
        report=dict(tag=tag,case=c,inputs=inputs(c)[0],seed=cases[c][0],setup=setup(obj),warmups_s=times[:5],wall_s=z,
                    setup_s=init,pid=os.getpid(),peak_gib=torch.cuda.max_memory_allocated()/2**30,hashes=h)
        if z:
            report['median_s']=statistics.median(z)
            if len(z)>1: report['sd_s']=statistics.stdev(z)
        atomic(R/f'live-{tag}-{c}.json',report)
        del ims
    atomic(out,report)
    print('MEDIAN',tag,c,report['median_s'],time.ctime())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['screen','main','pair'])
    p.add_argument('--protect',type=int,nargs='+',default=[4,5,6,8,10,12])
    args=p.parse_args()
    verify_stack()
    if args.mode=='screen': qualify(args.protect)
    else:timed(args.mode)
