from strict import *
from core import *
import xchamp as win
import collections
@torch.inference_mode()
def run():
 verify_stack()
 p=model();opt=install(p,12);win.configure(opt,'xnext')
 visits=Visits(p)
 rows=[]; active=False
 def stamp():
  e=torch.cuda.Event(enable_timing=True);e.record();return e
 def wrap(obj,name,key=None):
  before=getattr(obj,name)
  def wrapped(*args,**kwargs):
   if not active:return before(*args,**kwargs)
   t=stamp()
   y=before(*args,**kwargs)
   rows.append((key or name,t,stamp()))
   return y
  setattr(obj,name,wrapped)
 for k in ['gate','heads','norm']:wrap(win,k)
 wrap(win.qklib,'launch','qk');wrap(win.pvlib,'launch','pv')
 wrap(torch.Tensor,'softmax','softmax')
 def block(fn):
  def f(*args,**kwargs):
   nonlocal active
   t=stamp();active=True
   try:out=fn(*args,**kwargs)
   finally:active=False
   rows.append(('blocks',t,stamp()))
   return out
  return f
 original=win.F.linear
 def linear(x,w,*args,**kwargs):
  if not active:return original(x,w,*args,**kwargs)
  t=stamp()
  v=original(x,w,*args,**kwargs)
  names={(13824,4608):'qkv',(4608,4608):'attention_out',(24576,4608):'gate_up',(4608,12288):'down'}
  rows.append((names.get(tuple(w.shape),'modulation'),t,stamp()))
  return v
 win.F.linear=linear
 opt.clean_fns=[block(f)for f in opt.clean_fns]
 imgs,elapsed=call(opt,'main');visits.check()
 assert [bench.digest(im.tobytes())for im in imgs]==read(R/'base/main.json')['hashes']
 records=collections.defaultdict(list)
 for k,s,e in rows:records[k].append(s.elapsed_time(e))
 assert len(records['blocks'])==408
 for name,v in records.items():print('OP',name,len(v),sum(v)/1000,statistics.median(v))
 print('TOTAL',elapsed)
 atomic(R/'xtracelast.json',dict(total=elapsed,values=records,exact=True))
run()
