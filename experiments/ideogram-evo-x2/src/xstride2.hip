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
    y[r*1544+j]=out;
}
extern "C" int gate(const V*x,V*y,const H*lut,int rows,hipStream_t st){
    if(lut)act<true><<<dim3(6,rows),256,0,st>>>(x,y,lut);
    else act<false><<<dim3(6,rows),256,0,st>>>(x,y,lut);
    return hipGetLastError();
}

DEV float rd(float x){return fp(bf(x));}
template<bool ADD> __global__ void apply(const V* __restrict__ x,const V* __restrict__ w,const V* __restrict__ m,const V* r,V* y,const float* __restrict__ inv,int L,int stride){
 int row=blockIdx.x;int lane=threadIdx.x;
 float scale=inv[row];int t=row*576+lane;
 V a=x[t],b=w[lane],c=m[(row/L)*576+lane],d,out;
 if(ADD)d=r[t];
 #pragma unroll
 for(int i=0;i<8;i++){
  float z=rd(rd(fp(a[i])*scale)*fp(b[i]))*fp(c[i]);
  if(ADD)z=rd(z)+fp(d[i]);
  out[i]=bf(z);
 }
 y[row*stride+lane]=out;
}
extern "C" int mod(V*x,V*w,V*m,V*r,V*y,float*inv,int B,int L,int stride,hipStream_t st){
 if(r)apply<true><<<B*L,576,0,st>>>(x,w,m,r,y,inv,L,stride);
 else apply<false><<<B*L,576,0,st>>>(x,w,m,r,y,inv,L,stride);
 return hipGetLastError();
}
__global__ void rot(const H* __restrict__ x,const H*qw,const H*kw,const H*c,const H*s,const float*qi,const float*ki,float*q,float*k,float*v,int L){
 int t=blockIdx.x/18,h=blockIdx.x%18,col=threadIdx.x;
 int src=t*13824+h*256+col;
 int dst=((t/L*18+h)*L+t%L)*256+col;
 float u=fp(c[t*256+col]),z=fp(s[t*256+col])*(col<128?-1.f:1.f);
 #pragma unroll
 for(int p=0;p<2;p++){
  const H*w=p?kw:qw;
  float inv=(p?ki:qi)[blockIdx.x];
  int i=src+4608*p;
  float a=rd(rd(fp(x[i])*inv)*fp(w[col]));
  float b=rd(rd(fp(x[i^128])*inv)*fp(w[col^128]));
  (p?k:q)[dst]=rd(rd(a*u)+rd(b*z))*.25f;
 }
 v[dst]=fp(x[src+9216]);
}
extern "C" int heads(H*x,H*qw,H*kw,H*c,H*s,float*qi,float*ki,float*q,float*k,float*v,int B,int L,hipStream_t st){
 rot<<<B*L*18,256,0,st>>>(x,qw,kw,c,s,qi,ki,q,k,v,L);return hipGetLastError();
}

