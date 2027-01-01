import xchamp as xc
import torch,os,ctypes as c,statistics,random,json,time
from pathlib import Path
P=Path(os.environ['P'])
lib=c.CDLL(str(P/'libselectq.so'))
lib.launch.argtypes=xc.qklib.launch.argtypes
def active():
    assert not (P/'halt-iqk').exists() and not Path('pause').exists()
@torch.inference_mode()
def test(n,b,ids,rounds):
    gen=torch.Generator('cuda').manual_seed(n)
    q,k=[torch.randn((b,n,256),dtype=torch.bfloat16,device='cuda',generator=gen).float()*.25 for _ in range(2)]
    y=q.new_empty((b,n,n))
    def f(i):
        assert (xc.qklib if i==-1 else lib).launch(0,14 if i==-1 else i,b,n,*xc.ptr(q,k,y),xc.st())==0
    f(-1)
    ref=y.clone()
    assert torch.isfinite(ref).all()
    for i in ids:
        active()
        y.fill_(float('nan'))
        f(i)
        assert torch.equal(y.view(torch.int32),ref.view(torch.int32)),i
    values={j:[] for j in ids}
    a=torch.cuda.Event(enable_timing=True)
    z=torch.cuda.Event(enable_timing=True)
    rng=random.Random(309)
    for r in range(-3,rounds):
        active()
        rng.shuffle(ids)
        for i in ids:
            a.record()
            f(i)
            z.record()
            z.synchronize()
            if r>=0:values[i].append(a.elapsed_time(z))
    med=sorted((statistics.median(v),i)for i,v in values.items())
    print('QK',b,n,rounds,'base',statistics.median(values[-1]),'top',med[:4])
    return values,[i for t,i in med if i!=-1][:3]
if __name__=='__main__':
    log={}
    log['screen'],top=test(4137,18,[-1,*range(8),9,10,11,12,15],8)
    for b,n in [(18,4137),(18,4136),(18,4139),(36,4137)]:
        log[f'{b}-{n}'],_=test(n,b,[-1]+top,16)
    (P/'results/iqk.json').write_text(json.dumps(log))
