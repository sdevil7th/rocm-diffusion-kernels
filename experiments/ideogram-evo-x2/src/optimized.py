"""Single-device serial BF16 execution on a gfx1151 APU. Keep text and VAE on baseline math."""
import torch,json,os
from pathlib import Path
import fastblock,flash
from scripts.ideogram46_optimize import fuse_projections
from torch.nn.attention import sdpa_kernel,SDPBackend
from contextlib import contextmanager
from functools import partial
class Optimized:
    def __init__(self,pipe):
        self.pipe=pipe
        self.tr=pipe.transformer
        self.orig=self.tr.forward
        self.tr.forward=self.call
        self.settings={}
        self.plans=False
        self.tun=torch.cuda.tunable
        if Path('results/combo.json').exists() and Path('results/plans.csv').exists():
            self.tun.set_filename("results/plans.csv")
            self.tun.write_file_on_exit(False)
            self.tun.tuning_enable(False)
            self.plans=self.tun.read_file("results/plans.csv")
            self.tun.enable(False)
        self.dense=[]
        self.fast={}
        for block in self.tr.layers:
            fuse_projections(block)
            self.dense.append(block.forward)
        self.set()
    def set(self,blas='cublaslt',attn='aot',exact=0,clean=0,careful=False,matrix=False,**kw):
        self.settings=dict(blas=blas,attn=attn,exact=exact,clean=clean,careful=careful,**kw)
        if matrix:self.settings['matrix']=True
        self.exact=exact;self.clean=clean;self.careful=careful
        self.blas=blas
        self.attn=attn
        if attn=='aot':assert os.environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL')=='1'
        if blas=='tuned':assert self.plans
        self.index=0
        key=json.dumps([attn,kw],sort_keys=True)
        if key not in self.fast:
            fn=torch.nn.functional.scaled_dot_product_attention if attn=='aot' else partial(flash.attn,attn)
            self.fast[key]=[fastblock.install(b,fn,**kw) for b in self.tr.layers]
        self.fns=self.fast[key]
        if clean:
            hi_key='hi'+str((matrix,careful))
            if hi_key not in self.fast:
                if matrix:
                    from densemath import mm
                    hi=partial(mm,opt=(0,0,0,1,0))
                else:hi=partial(flash.attn,[128,32,8,1])
                self.fast[hi_key]=[fastblock.install(b,hi,rms=not careful,rope=not careful,gate=not careful) for b in self.tr.layers]
            self.clean_fns=self.fast[hi_key]
        self.current=None
    def call(self,*a,**k):
        assert k['segment_ids'] is None and k['reference_hidden_states'] is None and k['return_dict'] is False
        phase=0 if self.index<self.exact else (1 if self.index<self.clean else 2)
        quick=phase==2
        self.index+=1
        if self.current!=phase:
            self.current=phase
            active=self.fns if quick else (self.dense if phase==0 else self.clean_fns)
            for b,f in zip(self.tr.layers,active):
                b.forward=f
        if not quick:return self.orig(*a,**k)
        use_tune=self.blas=='tuned'
        torch.backends.cuda.preferred_blas_library('cublaslt' if use_tune else self.blas)
        if use_tune:self.tun.enable(True)
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION if self.attn=='aot' else SDPBackend.MATH):
                return self.orig(*a,**k)
        finally:
            if use_tune:self.tun.enable(False)
            torch.backends.cuda.preferred_blas_library('default')
    def reset(self):self.index=0
    @contextmanager
    def inference(self):
        self.reset()
        with sdpa_kernel(SDPBackend.MATH):
            yield
