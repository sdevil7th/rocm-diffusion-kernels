from strict import verify_stack,model,torch,time,Visits,save,read,R,bench,inputs,atomic,statistics,os
from core import run
import sys
@torch.inference_mode()
def check():
    verify_stack()
    assert not os.getenv('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL')
    obj=model()
    for m in (obj.vae,obj.text_encoder,obj.transformer):
        print('MODEL',type(m).__name__,{str(p.dtype) for p in m.parameters()})
        assert {p.dtype for p in m.parameters()}=={torch.bfloat16}
    audit=Visits(obj)
    for name in (sys.argv[1:] or ['main']):
        if (R/'control'/(name+'.json')).exists():raise RuntimeError('Duplicate capture')
        print('START',name,time.ctime())
        ims,lat=run(obj,name)
        audit.check()
        ok=save('control',name,ims,lat,steps=12,blocks=408)
        hashes=[bench.digest(x.tobytes())for x in ims]
        exact=hashes==read(R/'base'/(name+'.json'))['hashes']
        print('CONTROL',name,exact,ok,round(lat,4),time.ctime(),flush=True)
        if not exact: raise ValueError('Check archived controls before continuing')
        if (R.parent/'pause').exists(): break
if __name__=='__main__':check()
