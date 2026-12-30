from pathlib import Path
from scripts import ideogram46_benchmark as bench
from scripts.ideogram46_compare import compare
from PIL import Image
import torch,os,json,time,statistics,sys,gc
from diffusers import Ideogram46Pipeline
cases={'main':(1,bench.POSTER),**{k:(s,p) for k,s,p in [["market",101,"An aerial photograph of a crowded flower market in Amsterdam, many tiny colorful stalls and bicycles along a canal, bright sunlight and realistic reflections on the water, summer day."],["poster",7,"A vintage travel poster of a red sailboat under the stars, bold cream lettering reads \"NORTH SEA\", navy blue and amber screen print on textured paper."],["fox",42,"A close portrait photograph of a red fox sitting beside a stream, green pine trees in the background, soft morning light, sharp eyes and detailed fur, light snow."],["portrait",29,"A studio portrait of a smiling elderly woman with silver hair and round glasses, holding a blue ceramic cup, natural window light, shallow depth of field and detailed skin."],["lake",57,"A wide landscape photograph of snow covered mountains reflected in a still lake, bright golden autumn trees along the shore, blue sky with thin white clouds, clear morning sunlight."],["cats",82,"A children's book illustration of two orange cats reading under a green umbrella while it rains heavily, watercolor on white paper, playful expressions, soft pastel colors."]]}}
EXTRA={'glass':(188,'A close photograph of a stained-glass panel of a hummingbird with sparkling ruby wings, ornate lead lines, blue and amber shards, backlit by the morning sun.'),
       'neon':(803,'Rainy Tokyo street at night, a small yellow cafe sign reads "OPEN", red umbrellas, bright wet reflections and bicycles, documentary photography, realistic textures.')}

cases.update(EXTRA)
cases['pair']=cases['main']
order=['main','glass','market','pair','neon','poster','fox','lake','cats','portrait']
R=Path('results')
R.mkdir(exist_ok=True)
def model():
    assert Path(os.environ['SNAP']).name==bench.REVISION
    now=time.monotonic()
    print('LOAD',time.ctime(),torch.__version__,torch.cuda.get_device_name())
    p=Ideogram46Pipeline.from_pretrained(os.environ['SNAP'],local_files_only=True,use_safetensors=True,dtype=torch.bfloat16)
    p.to("cuda")
    p.set_progress_bar_config(disable=True)
    torch.cuda.synchronize()
    print('LOADED',time.monotonic()-now,torch.cuda.memory_allocated()/2**30)
    return p
def inputs(c):
    seed,p=cases[c]
    kw=bench.workload('pair' if c=='pair'else 'poster',None)
    kw['prompt']=[p]
    return kw,lambda:torch.Generator('cuda').manual_seed(seed)
def passed(m):
    return m['mae']<=4.518768310546875 and m['ssim']>=.9143664990842636 and (m['psnr_db'] is None or m['psnr_db']>=22.18976206094066)
def save(tag,c,imgs,sec,**extra):
    d=R/tag;d.mkdir(exist_ok=True)
    scores=[]
    for i,im in enumerate(imgs):
        assert im.size==(1024,1024) and im.mode=='RGB'
        fn=f'{c}{i}.png'
        im.save(d/fn)
        if tag!='base':
            with Image.open(R/'base'/fn) as ref:m=compare(ref,im)
            scores.append(dict(**m,passed=passed(m)))
    record=dict(tag=tag,case=c,seconds=sec,hashes=[bench.digest(im.tobytes())for im in imgs],metrics=scores,**extra)
    (d/(c+'.json')).write_text(json.dumps(record,indent=2))
    print('RESULT',tag,c,round(sec,4),[(round(m['mae'],4),round(m['ssim'],4),m['passed'])for m in scores],time.ctime())
    return all(m['passed']for m in scores)
def run(pipe,c):
    kw,new=inputs(c)
    g=new()
    torch.cuda.synchronize()
    t=time.perf_counter()
    imgs=pipe(**kw,generator=g).images
    torch.cuda.synchronize()
    return imgs,time.perf_counter()-t
@torch.inference_mode()
def baseline():
    p=model()
    events=[]
    def mark(name):
        e=torch.cuda.Event(enable_timing=True);e.record();events.append((name,e))
    def before(m,a,k):
        mark('T')
        if len(events)==1:
            v=k['segment_ids']
            print('SEGMENTS',k['hidden_states'].shape, None if v is None else v.unique().tolist())
    def after(*_):mark('D')
    p.transformer.register_forward_pre_hook(before,with_kwargs=True)
    p.transformer.register_forward_hook(after)
    def probe(j):
        def f(m,args,kw):
            mark('b'+str(j))
            if not (Path('tmp/block.pt')).exists() and j==1:
                torch.save((args,kw),'tmp/block.pt')
                print('BLOCK',list(kw.keys()),len(args))
        return f
    for j,b in enumerate(p.transformer.layers):b.register_forward_pre_hook(probe(j),with_kwargs=True)
    for c in order:
        if (R/'base'/(c+'.json')).exists():continue
        print('START',c,time.ctime())
        events.clear()
        imgs,sec=run(p,c)
        assert sum(n=='T'for n,_ in events)==12
        stamps=[(n,events[0][1].elapsed_time(e))for n,e in events]
        save('base',c,imgs,sec,denoiser_ms=stamps[-1][1],events=stamps,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        if Path('pause-base').exists():break
if __name__=='__main__':baseline()
