#include <hip/hip_runtime.h>
using H=unsigned short;
using V=H __attribute__((ext_vector_type(8)));
using D=short __attribute__((ext_vector_type(4)));
using A=float __attribute__((ext_vector_type(4)));
#define DEV __device__ __forceinline__
DEV H bf(float x){unsigned u=__float_as_uint(x);return (u+0x7fff+((u>>16)&1))>>16;}
DEV float fp(H x){return __uint_as_float((unsigned)x<<16);}
template<bool LUT> __global__ void act(const V* __restrict__ x,V* __restrict__ y,const H* __restrict__ lut){
    int j=blockIdx.x*256+threadIdx.x;
    int r=blockIdx.y;
    V a=x[r*3072+j],u=x[r*3072+1536+j],out;
    #pragma unroll
    for(int i=0;i<8;i++){
        float t=fp(a[i]);
        float silu=LUT?fp(lut[a[i]]):fp(bf(t*__frcp_rn(1.f+__builtin_amdgcn_exp2f(-1.4426950408889634f*t))));
        out[i]=bf(silu*fp(u[i]));
    }
    y[r*1536+j]=out;
}
extern "C" int gate(const V*x,V*y,const H*lut,int rows,hipStream_t st){
    if(lut)act<true><<<dim3(6,rows),256,0,st>>>(x,y,lut);
    else act<false><<<dim3(6,rows),256,0,st>>>(x,y,lut);
    return hipGetLastError();
}
