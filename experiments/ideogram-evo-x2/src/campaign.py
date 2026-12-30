"""Strict native EVO runs in a fresh dedicated directory. No previously computed features."""
import argparse,sys,os,statistics,time,hashlib
from pathlib import Path
from strict import (verify_stack, model, torch, Visits, save, read, R, bench, inputs, atomic,
                    order, cases, install, setup, call)
from core import run

def digest(ims):return [bench.digest(im.tobytes()) for im in ims]

def stop():
    if Path('pause').exists():raise SystemExit(75)

def source(mode):
    deps=['strict.py','core.py','fastblock.py','optimized.py','densemath.py','campaign.py',
          'scripts/ideogram46_attention.py','scripts/ideogram46_optimize.py']
    if mode=='unfused':deps+=['unfused.py']
    return {x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in deps}

def build(mode):
    p=model()
    if mode=='base':
        assert os.getenv('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL') is None
        return p,None
    if mode=='unfused':
        from unfused import install as fallback
        return p,fallback(p)
    assert mode.startswith("clean") and mode[5:].isdigit()
    return p,install(p,int(mode[5:]))

def parameters(mode,obj):
    s=setup(obj) if obj else dict(timesteps=12,counts=[34]*12,dtype='bfloat16',precise=12,fast=0,fresh_noise=True,stages='uncached')
    return dict(**s,mode=mode,source=source(mode))

def check(p,obj,mode,opts):
    vis=Visits(p)
    passed=True
    total=exact=0
    failures=[]
    for name in (opts.only or ['main','glass','market','pair','poster','neon','fox','lake','cats','portrait']):
        stop()
        path=R/mode/(name+'.json')
        if path.exists():
            rec=read(path)
            assert rec['setup']==parameters(mode,obj) and rec['visit_count']==408
        else:
            print('CHECK',mode,name,time.ctime(),flush=True)
            images,sec=call(obj,name)
            vis.check()
            save(mode,name,images,sec,setup=parameters(mode,obj),visit_count=408)
            rec=read(path)
            del images
        base=read(R/'base'/(name+'.json'))
        assert len(base['hashes'])==len(rec['hashes'])==len(rec['metrics'])
        for m,h,ref in zip(rec['metrics'],rec['hashes'],base['hashes'],strict=True):
            assert m['exact']==(h==ref)
            total+=1; exact+=int(h==ref)
            if not m['passed']:passed=False
            if h!=ref:failures.append(name)
        print('MATCH',mode,name,exact,total,passed,flush=True)
        if not passed or (opts.require_exact and failures):break
    for h in vis.handles:h.remove()
    summary=dict(mode=mode,total=total,exact=exact,all_passed=passed and total==11,nonidentical=failures,setup=parameters(mode,obj))
    print('QUALITY',mode,total,exact,passed,time.ctime(),flush=True)
    if not opts.only:
        atomic(R/(mode+'-quality.json'),summary)
    if not passed or (opts.require_exact and failures):raise SystemExit(3)
    if not opts.only:assert total==11

def measure(p,obj,mode,opts):
    case=opts.time
    expected=read(R/mode/(case+'.json'))
    report=R/('timed-'+mode+'-'+case+'.json')
    assert not report.exists()
    if mode!='base':
        s=read(R/(mode+'-quality.json'))
        assert s['all_passed'] and s['total']==11 and expected['setup']==s['setup']==parameters(mode,obj)
        if opts.require_exact:assert s['exact']==11
    data=dict(mode=mode,case=case,source=source(mode),setup=parameters(mode,obj),kw=inputs(case)[0],seed=cases[case][0],
              hashes=[],warmups_s=[],wall_s=[])
    for j in range(15):
        stop()
        if j==5:torch.cuda.reset_peak_memory_stats()
        images,sec=call(obj,case) if obj else run(p,case)
        h=digest(images)
        assert h==expected['hashes'],(j,h,expected['hashes'])
        del images
        data['hashes'].append(h)
        data['warmups_s' if j<5 else 'wall_s'].append(sec)
        z=data['wall_s']
        if z:data['median_s']=statistics.median(z)
        if len(z)>1:data['sd_s']=statistics.stdev(z)
        data['peak_gib']=torch.cuda.max_memory_allocated()/2**30
        atomic(R/('live-'+mode+'-'+case+'.json'),data)
        print('CALL',mode,case,j+1,round(sec,4),time.ctime(),flush=True)
    atomic(report,data)
    print('MEDIAN',mode,case,data['median_s'],time.ctime())

@torch.inference_mode()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('mode')
    a.add_argument('--require-exact',action='store_true')
    g=a.add_mutually_exclusive_group()
    g.add_argument('--only',nargs='+',choices=order)
    g.add_argument('--time',choices=('main','pair'))
    opts=a.parse_args()
    stop()
    verify_stack()
    assert read(R/'control/main.json')['hashes']==read(R/'base/main.json')['hashes']
    p,obj=build(opts.mode)
    if opts.time:measure(p,obj,opts.mode,opts)
    else:
        assert obj is not None
        check(p,obj,opts.mode,opts)
if __name__=='__main__':main()
