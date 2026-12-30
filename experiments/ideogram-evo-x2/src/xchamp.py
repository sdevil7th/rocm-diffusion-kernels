"""Exact EVO candidate, inference only. Run with the pinned native BF16 pipeline."""
import torch
import torch.nn.functional as F
import ctypes as c
g=c.CDLL('./libxstride2.so')
P=c.c_void_p;I=c.c_int
g.mod.argtypes=[P]*6+[I]*3+[P];g.gate.argtypes=[P]*3+[I,P]
g.heads.argtypes=[P]*10+[I,I,P]
def st():return torch.cuda.current_stream().cuda_stream
def ptr(*args):return [a.data_ptr() if a is not None else None for a in args]
m=c.CDLL('./libxmean.so')
m.invoke.argtypes=[P,P,I,I,I,I,I,c.c_float,P]
def reduction(x,eps,u=4,mode=2):
 n=x.size(-1)
 y=torch.empty((*x.shape[:-1],1),device=x.device)
 assert n in (256,4608) and x.stride(-1)==1
 assert m.invoke(*ptr(x,y),n,y.numel(),x.stride(1),u,mode,eps,st())==0
 return y

inv=reduction
def norm(layer,x,m,r=None,pad=0):
 B,L,D=x.shape
 assert D==4608 and m.shape==(B,1,D) and m.is_contiguous() and x.is_contiguous()
 v=inv(x,layer.eps)
 assert pad%8==0
 y=x.new_empty((B,L,D+pad))[...,:D]
 assert g.mod(*ptr(x,layer.weight,m,r,y,v),B,L,(D+pad)//8,st())==0
 return y
lut=None
def gate(x):
 global lut
 if lut is None:lut=F.silu(torch.arange(65536,device=x.device).to(torch.int16).view(torch.bfloat16))
 y=x.new_empty((*x.shape[:-1],12352))[...,:12288]
 assert g.gate(*ptr(x,y,lut),y.numel()//12288,st())==0
 return y
def heads(a,x,rope):
 B,L,D=x.shape
 assert D==13824 and x.is_contiguous()
 u,v=rope
 assert u.shape==v.shape==(B,L,256) and u.dtype==v.dtype==torch.bfloat16
 q,k,_=[t.view(B,L,18,256) for t in x.chunk(3,-1)]
 qi=inv(q,a.norm_q.eps);ki=inv(k,a.norm_k.eps)
 o=[torch.empty((B*18,L,256),device=x.device,dtype=torch.float32)for _ in range(3)]
 assert g.heads(*ptr(x,a.norm_q.weight,a.norm_k.weight,u.contiguous(),v.contiguous(),qi,ki,*o),B,L,st())==0
 return o
qklib=c.CDLL('./libxq4.so')
pvlib=c.CDLL('./libxpf3.so')
qklib.launch.argtypes=[I]*4+[P]*4
pvlib.launch.argtypes=[I]*3+[P]*4
def mm(q,k,v):
 b,n,d=q.shape
 assert d==256 and b in (18,36) and n in (4136,4137,4139)
 assert all(t.size()==q.size() and t.is_contiguous() and t.dtype==torch.float32 for t in (q,k,v))
 scores=q.new_empty((b,n,n))
 assert qklib.launch(0,14,b,n,*ptr(q,k,scores),st())==0
 probs=scores.softmax(-1)
 del scores
 out=torch.empty((b//18,n,4608),device=q.device,dtype=torch.bfloat16)
 assert pvlib.launch(22,b,n,*ptr(probs,v,out),st())==0
 return out
def row_pad(w,extra):
 # Retain the input width. Only the distance between adjacent rows changes.
 return F.pad(w,(0,extra))[:,:w.size(1)] if extra else w
def build(b,ver,extra=(288,32,32,64),qpad=32,gpad=0):
 a=b.attention;f=b.feed_forward
 assert f.w2.bias is None and a.to_out[0].bias is None
 qwt,owt,uwt,dwt=[row_pad(w,n) for w,n in zip([a.qkv_weight,a.to_out[0].weight,f.gate_up_weight,f.w2.weight],extra)]
 def forward(x,mask,rope,adaln):
  assert mask is None and x.dtype==torch.bfloat16 and x.is_cuda and not torch.is_grad_enabled()
  B,L,D=x.shape
  u,g,d,h=b.adaln_modulation(adaln).chunk(4,-1)
  z=norm(b.attention_norm1,x,1+u,pad=qpad)
  Q,K,V=heads(a,F.linear(z.view(-1,D),qwt).view(B,L,-1),rope)
  y=mm(Q,K,V)
  del Q,K,V,z
  x=norm(b.attention_norm2,F.linear(y,owt),torch.tanh(g),x)
  z=norm(b.ffn_norm1,x,1+d,pad=gpad)
  w=gate(F.linear(z.view(-1,D),uwt).view(B,L,-1))
  return norm(b.ffn_norm2,F.linear(w.view(-1,12288),dwt).view(B,L,D),torch.tanh(h),x)
 return forward
def configure(obj,ver):
 assert ver=='xnext' and obj.clean==12 and not obj.plans
 obj.clean_fns=[build(b,ver) for b in obj.tr.layers]


