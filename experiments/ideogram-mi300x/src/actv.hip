#include <hip/hip_runtime.h>
using H=unsigned short;
using V8=H __attribute__((ext_vector_type(8)));
#define DEV __device__ __forceinline__
DEV H bf(float x){unsigned u=__float_as_uint(x);return (u+0x7fff+((u>>16)&1))>>16;}
DEV float fp(H x){return __uint_as_float((unsigned)x<<16);}
template<int V,int T,int A,int Policy> __global__ void actv(const H* __restrict__ x,H* __restrict__ y,const H* __restrict__ lut,int rows){
    using Vec=H __attribute__((ext_vector_type(V)));
    int p=blockIdx.x*T+threadIdx.x;
    constexpr int half=12288/V;
    int row=p/half;
    if(row>=rows){reinterpret_cast<Vec*>(y)[p]=Vec{};return;}
    int col=p+row*half;
    const Vec* xx=reinterpret_cast<const Vec*>(x);
    Vec a=Policy&1?__builtin_nontemporal_load(xx+col):xx[col];
    Vec u=Policy&1?__builtin_nontemporal_load(xx+col+half):xx[col+half];
    Vec out;
    #pragma unroll
    for(int i=0;i<V;i++){
        float t=fp(a[i]);
        H si;
        if constexpr(A==0)si=lut[a[i]];
        if constexpr(A==1)si=bf(t*__frcp_rn(1.f+__builtin_amdgcn_exp2f(-1.4426950408889634f*t)));
        if constexpr(A==2)si=bf(t/(1.f+expf(-t)));
        if constexpr(A==3)si=bf(t*(1.f/(1.f+expf(-t))));
        if constexpr(A==4)si=bf(t/(1.f+__expf(-t)));
        if constexpr(A==5)si=bf(t*__frcp_rn(1.f+expf(-t)));
        if constexpr(A==6){
            unsigned key=unsigned(a[i])&0x7fff;
            si=(key>=0x3900&&key<0x4200)?bf(t/(1.f+expf(-t))):lut[a[i]];
        }
        out[i]=bf(fp(si)*fp(u[i]));
    }
    if constexpr(Policy&2)__builtin_nontemporal_store(out,reinterpret_cast<Vec*>(y)+p);
    else reinterpret_cast<Vec*>(y)[p]=out;
}
extern "C" int apply(const H*x,H*y,const H*lut,int n,int rows,int mode,hipStream_t stream){
    if(rows<n||rows>4608||n<=0||!lut)return -2;
    #define SEL(M,V,T,A,P) case M:actv<V,T,A,P><<<rows*(12288/(V*T)),T,0,stream>>>(x,y,lut,n);break
    #define POL(M,V,T,A) SEL(M,V,T,A,0);SEL(M+1,V,T,A,1);SEL(M+2,V,T,A,2);SEL(M+3,V,T,A,3)
    #define TY(M,A) POL(M,8,256,A);POL(M+4,8,128,A);POL(M+8,8,64,A);POL(M+12,8,512,A);POL(M+16,4,256,A);POL(M+20,4,128,A);POL(M+24,4,64,A);POL(M+28,2,128,A)
    switch(mode){
        TY(0,0); TY(32,1); TY(64,2); TY(96,3);TY(128,4);TY(160,5);TY(192,6);
        default:return -3;
    }
    return hipGetLastError();
}
