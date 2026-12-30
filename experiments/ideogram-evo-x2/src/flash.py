"""Unmasked full attention, for Ideogram 4.6 homogeneous text-only batches on gfx1151."""
import torch,triton
import triton.language as tl
import torch.nn.functional as F

@triton.jit
def _full(Q,K,V,O,L,sqb,sqh,sqn,skb,skh,skn,svb,svh,svn,M:tl.constexpr,N:tl.constexpr,MODE:tl.constexpr):
    h=tl.program_id(1)
    b=tl.program_id(2)
    i=tl.program_id(0)*M+tl.arange(0,M)
    d=tl.arange(0,256)
    j=tl.arange(0,N)
    q=tl.load(Q+b*sqb+h*sqh+i[:,None]*sqn+d[None,:],i[:,None]<L,0.)
    hi=tl.full((M,),-float("inf"),tl.float32)
    den=tl.zeros((M,),tl.float32)
    out=tl.zeros((M,256),tl.float32)
    for start in range(0,L,N):
        idx=start+j
        k=tl.load(K+b*skb+h*skh+idx[:,None]*skn+d[None,:],idx[:,None]<L,0.)
        score=tl.dot(q,tl.trans(k))*(1.4426950408889634/16.)
        score=tl.where(idx[None,:]<L,score,-float("inf"))
        peak=tl.maximum(hi,tl.max(score,axis=1))
        prob=tl.exp2(score-peak[:,None])
        scale=tl.exp2(hi-peak)
        den=scale*den+tl.sum(prob,1)
        v=tl.load(V+b*svb+h*svh+idx[:,None]*svn+d[None,:],idx[:,None]<L,0.)
        high=prob.to(v.dtype)
        out=tl.dot(high,v,out*scale[:,None])
        if MODE==1:
            low=(prob-high.to(tl.float32)).to(v.dtype)
            out=tl.dot(low,v,out)
        elif MODE==2:
            low=(prob-high.to(tl.float32)).to(v.dtype)
            tiny=(prob-high.to(tl.float32)-low.to(tl.float32)).to(v.dtype)
            out=tl.dot(low,v,out)
            out=tl.dot(tiny,v,out)
        hi=peak
    tl.store(O+((b*L+i[:,None])*18+h)*256+d[None,:],out/den[:,None],i[:,None]<L)
def flash(q,k,v,config):
    assert q.shape==k.shape==v.shape and q.ndim==4
    B,H,L,D=q.shape
    assert H==18 and D==256 and all(x.stride(-1)==1 and x.is_cuda and x.dtype==torch.bfloat16 for x in (q,k,v))
    M,N,waves=config[:3]
    mode=config[3] if len(config)>3 else 0
    o=q.new_empty((B,L,18,256))
    _full[(triton.cdiv(L,M),18,B)](q,k,v,o,L,*q.stride()[:3],*k.stride()[:3],*v.stride()[:3],M,N,mode,num_warps=waves,num_stages=1)
    return o.transpose(1,2)
def attn(kind,q,k,v):
    if kind=='sdpa':return F.scaled_dot_product_attention(q,k,v)
    if kind=='contiguous':return F.scaled_dot_product_attention(q.contiguous(),k.contiguous(),v.contiguous())
    if kind=='half':return F.scaled_dot_product_attention(q.half(),k.half(),v.half()).bfloat16()
    if kind=='math':
        from torch.nn.attention import sdpa_kernel,SDPBackend
        with sdpa_kernel(SDPBackend.MATH):return F.scaled_dot_product_attention(q,k,v)
    return flash(q,k,v,kind)

