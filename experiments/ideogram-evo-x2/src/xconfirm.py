"""Serial, cold model per process. No prompt specific output or feature reuse."""
from strict import *
from core import *
from xchamp import configure
import hashlib
from pathlib import Path
def sources():
 return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(k) for k in
 ('xconfirm.py','xchamp.py','xq4.hip','xpf3.hip','xstride2.hip','xmean.hip','libxstride2.so','libxmean.so','libxq4.so','libxpf3.so','core.py','campaign.py','strict.py','optimized.py','scripts/ideogram46_optimize.py','scripts/ideogram46_benchmark.py','scripts/ideogram46_attention.py'))}
@torch.inference_mode()
def check():
 tag=sys.argv[1];phase=sys.argv[2]
 d=R/tag;d.mkdir(exist_ok=True)
 verify_stack()
 p=model(); obj=install(p,12);configure(obj,tag)
 assert obj.clean==12 and obj.exact==0
 report=dict(variant=tag,revision=bench.REVISION,source=sources(),phase=phase,device=torch.cuda.get_device_name(),torch=str(torch.__version__),hip=torch.version.hip,steps=12,count=34,dtype='bfloat16',fresh=True,raw=[])
 f=d/(phase+'.json')
 assert not f.exists()
 if phase=='panel':
  visits=Visits(p); workload=['main','glass','neon','pair']+[k for k in order if k not in ['main','glass','neon','pair']]
 else:
  assert phase=='poster'
  test=read(d/'panel.json')
  assert test['passed']==11 and test['source']==report['source']
  visits=None;workload=['main']*15
 passed=0
 for idx,case in enumerate(workload):
  assert not Path('pause').exists()
  im,sec=call(obj,case)
  if visits:visits.check()
  hashes=[bench.digest(v.tobytes())for v in im]
  ref=read(R/'base'/(case+'.json'))['hashes']
  match=hashes==ref
  if visits:
   for j,img in enumerate(im):img.save(d/(case+str(j)+'.png'))
  if match:passed+=len(hashes)
  report['raw'].append(dict(name=case,rgb=hashes,ref=ref,seconds=sec,match=match,visits=408 if visits else None,seed=cases[case][0]))
  report['passed']=passed
  atomic(f,report)
  print('MATCH',tag,phase,idx+1,case,sec,match,passed,time.ctime(),flush=True)
  if not match:raise SystemExit(2)
 if visits:assert passed==11
 else:
  vals=[r['seconds']for r in report['raw'][5:]]
  report.update(median=statistics.median(vals),sd=statistics.stdev(vals),low=min(vals),high=max(vals),warmups=5,measured=len(vals))
  print('MEDIAN',report['median'],report['sd'],time.ctime(),flush=True)
  atomic(f,report)
if __name__=='__main__':check()

