"""Use explicit FP32 bmm and softmax to avoid extra all-masked-row processing for dense self-attention."""
import torch
import torch.nn.functional as F
def mm(q,k,v,opt):
    B,H,N,D=q.shape
    assert k.shape==v.shape==q.shape and H==18 and D==256
    qc,kc,vc=[x.flatten(0,1).float() for x in (q,k,v)]
    dq,dk,dv,pack,scale=opt
    pad=(-N)%128
    if pack:
        qc,kc,vc=[x.contiguous()for x in (qc,kc,vc)]
    def right(x):return F.pad(x,(0,0,0,pad))
    if dq:qc=right(qc)
    if dk:kc=right(kc)
    if scale:score=torch.bmm(qc,kc.transpose(1,2))
    else:score=torch.bmm(qc*.25,(kc*.25).transpose(1,2))
    if dq or dk:score=score[:,:N,:N].contiguous()
    if scale:score.mul_(1/16)
    prob=score.softmax(-1)
    del score
    if dv:prob=F.pad(prob,(0,pad));vc=right(vc)
    if dq:prob=right(prob)
    y=torch.bmm(prob,vc)
    return y[:,:N,:].view(B,H,N,D).bfloat16()
