// LD belongs to the physical input matrix only. No extra tokens enter a reduction.
#include "mapping.hip"
#include "norm.hip"
extern "C" int row_catalog(int m,int n,int k,int gap,int pack,Catalog** out) {
    *out=nullptr;
    if(m<1 || n<1 || k<1 || pack<1 || pack>3) return -1;
    if(pack==1 && (gap<8 || gap>512 || gap%8))return -1;
    if(pack!=1 && (gap || k%32 || m%16 || n%16))return -1;
    auto c = new Catalog();
    c->m=m; c->n=n; c->k=k; c->kind=1; c->gap=gap; c->pack=pack;
    int rc;
    try {rc=c->enumerate_lt();} catch(...) {delete c;return -900;}
    if(rc || c->ids.empty()){delete c;return rc?rc:-2;}
    *out=c;
    return int(c->ids.size());
}
extern "C" int row_norm(const H*x,const H*w,const H*m,H*y,float eps,int rows,int gap,hipStream_t st) {
    if(rows!=4137 || gap<8 || gap>512 || gap%8) return -1;
    norm<256,false><<<rows,256,0,st>>>(x,w,m,nullptr,y,eps,rows,4608+gap);
    return hipGetLastError();
}
using V8=H __attribute__((ext_vector_type(8)));
template<bool stream>
__global__ void gate_pitch(const V8* __restrict__ x, const H* lut,V8* __restrict__ out,int pitch){
    int row=blockIdx.x/6, col=(blockIdx.x%6)*256+threadIdx.x;
    int pos=row*3072+col;
    V8 gate=stream?__builtin_nontemporal_load(x+pos):x[pos];
    V8 up=stream?__builtin_nontemporal_load(x+pos+1536):x[pos+1536];
    V8 value;
    #pragma unroll
    for(int i=0;i<8;++i)value[i]=bf(fp(lut[gate[i]])*fp(up[i]));
    if(stream)__builtin_nontemporal_store(value,out+row*pitch+col);
    else out[row*pitch+col]=value;
}
extern "C" int row_gate(const V8*x,const H*lut,V8*y,int gap,int nt,hipStream_t st) {
    if(gap<8||gap>512||gap%8)return -1;
    if(nt)gate_pitch<true><<<4137*6,256,0,st>>>(x,lut,y,1536+gap/8);
    else gate_pitch<false><<<4137*6,256,0,st>>>(x,lut,y,1536+gap/8);
    return hipGetLastError();
}

// Each 18,432-value conditioning vector contains scale, gate, scale, gate.
// Both functions use all BF16 inputs, no prompt or step is encoded.
__global__ void affine_tables(const V8* in, V8* out,const H* tables) {
    const int idx=blockIdx.x*192+threadIdx.x;
    V8 p=in[idx];
    V8 y;
    const H* f=tables+((blockIdx.x/3)&1)*65536;
    #pragma unroll
    for(int i=0;i<8;++i)y[i]=f[p[i]];
    out[idx]=y;
}
extern "C" int prepare_scales(const V8*x,V8*y,const H*tables,int groups,hipStream_t stream) {
    if(!x||!y||!tables||groups<1||groups>34)return -1;
    affine_tables<<<groups*12,192,0,stream>>>(x,y,tables);
    return hipGetLastError();
}
