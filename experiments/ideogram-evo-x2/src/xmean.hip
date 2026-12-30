#include <hip/hip_runtime.h>
using H=unsigned short;
#define D __device__ __forceinline__
D float fp(H h){return __uint_as_float((unsigned)h<<16);}
template<int K,int U> __global__ void red(H* __restrict__ x,float*y,int L,int stride,int mode,float eps){
 int i=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
 if(i>=L)return;
 int start=K==4608?i*K:(i/18*stride+i%18*K);
 using vec=H __attribute__((ext_vector_type(U)));
 float v[U]={};
 #pragma unroll 4
 for(int a=0;a<K;a+=32*U){
  vec f=((const vec*)(x+start+a))[l];
  #pragma unroll
  for(int j=0;j<U;j++){float z=fp(f[j]);v[j]+=z*z;}
 }
 float p=v[0];
 #pragma unroll
 for(int j=1;j<U;j++)p+=v[j];
 #pragma unroll
 for(int step=1;step<32;step*=2)p+=__shfl_down(p,step,32);
 if(l==0){
  p*=1.f/K;
  y[i]=mode==0?p:mode==1?rsqrtf(p+eps):mode==2?(float)::rsqrt((double)(p+eps)):1.f/sqrtf(p+eps);
 }
}
#define R(N,U) red<N,U><<<(L+3)/4,128,0,s>>>(x,y,L,stride,mode,e)
extern "C" int invoke(H*x,float*y,int N,int L,int stride,int u,int mode,float e,hipStream_t s){
 if(N==256){if(u==4)R(256,4);else if(u==2)R(256,2);else R(256,8);}
 else{if(u==4)R(4608,4);else if(u==2)R(4608,2);else R(4608,8);}
 return hipGetLastError();
}
