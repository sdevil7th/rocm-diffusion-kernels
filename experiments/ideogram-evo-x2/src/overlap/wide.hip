#include <hip/hip_runtime.h>
using H=unsigned short;
using V=H __attribute__((ext_vector_type(4)));
using A=float __attribute__((ext_vector_type(4)));
#define DEV __device__ __forceinline__
DEV float fp(H x){return __uint_as_float((unsigned)x<<16);}
DEV float rd(float x){unsigned u=__float_as_uint(x);return __uint_as_float((u+0x7fff+((u>>16)&1))&0xffff0000);}
template<int W,int SEPARATE>
__global__ void generate(const V* __restrict__ x,const V*qw,const V*kw,const V*c,const V*s,float eq,float ek,A*q,A*k,A*v,int L){
 int wave=threadIdx.x/32, lane=threadIdx.x%32;
 int i=blockIdx.x*W+wave;
 if(i>=18*L)return;
 int t=i/18,h=i%18;
 int base=t*3552+h*64+lane;
 int out=((t/L*18+h)*L+t%L)*64+lane;
 if(!SEPARATE||blockIdx.y==2){
  V va=x[base+2304],vb=x[base+2304+32];A a,b;
  #pragma unroll
  for(int j=0;j<4;j++){a[j]=fp(va[j]);b[j]=fp(vb[j]);}
  v[out]=a;v[out+32]=b;
  if(SEPARATE)return;
 }
 V ca=c[t*64+lane],cb=c[t*64+lane+32],sa=s[t*64+lane],sb=s[t*64+lane+32];
 #pragma unroll
 for(int idx=0;idx<(SEPARATE?1:2);idx++){
  int p=SEPARATE?blockIdx.y:idx;
  int start=base+1152*p;
  V a=x[start],b=x[start+32];
  const V*w=p?kw:qw;
  V wa=w[lane],wb=w[lane+32];
  float sums[4];
  #pragma unroll
  for(int j=0;j<4;j++){float r=fp(a[j]),z=fp(b[j]);sums[j]=r*r+z*z;}
  float r=sums[0]+sums[1]+sums[2]+sums[3];
  #pragma unroll
  for(int step=1;step<32;step*=2)r+=__shfl_down(r,step,32);
  r=__shfl(r,0,32);
  float scale=(float)::rsqrt((double)(r*(1.f/256.f)+(p?ek:eq)));
  A left,right;
  #pragma unroll
  for(int j=0;j<4;j++){
    float u=rd(rd(fp(a[j])*scale)*fp(wa[j]));
    float z=rd(rd(fp(b[j])*scale)*fp(wb[j]));
    left[j]=rd(rd(u*fp(ca[j]))+rd(z*(-fp(sa[j]))))*.25f;
    right[j]=rd(rd(z*fp(cb[j]))+rd(u*fp(sb[j])))*.25f;
  }
  (p?k:q)[out]=left;(p?k:q)[out+32]=right;
 }
}
#define RUN(i,W,S) case i:generate<W,S><<<dim3((L*18+W-1)/W,S?3:1,1),W*32,0,stream>>>(x,qw,kw,c,s,eq,ek,q,k,v,L);break
extern "C" int rot(int id,const V*x,const V*qw,const V*kw,const V*c,const V*s,float eq,float ek,A*q,A*k,A*v,int L,hipStream_t stream){
 switch(id){
 RUN(0,1,0);RUN(1,2,0);RUN(2,4,0);RUN(3,8,0);RUN(4,16,0);
 RUN(5,1,1);RUN(6,2,1);RUN(7,4,1);RUN(8,8,1);RUN(9,16,1);
 default:return -1;
 }
 return hipGetLastError();
}
using G8=H __attribute__((ext_vector_type(8)));
DEV H bf(float x){unsigned u=__float_as_uint(x);return (u+0x7fff+((u>>16)&1))>>16;}
template<bool LUT> __global__ void act(const G8* __restrict__ x,G8* __restrict__ y,const H* __restrict__ lut){
    int j=blockIdx.x*256+threadIdx.x;
    int r=blockIdx.y;
    G8 a=x[r*3120+j],u=x[r*3120+1536+j],out;
    #pragma unroll
    for(int i=0;i<8;i++){
        float t=fp(a[i]);
        float silu=LUT?fp(lut[a[i]]):fp(bf(t*__frcp_rn(1.f+__builtin_amdgcn_exp2f(-1.4426950408889634f*t))));
        out[i]=bf(silu*fp(u[i]));
    }
    y[r*1544+j]=out;
}
extern "C" int gate(const G8*x,G8*y,const H*lut,int rows,hipStream_t st){
    if(lut)act<true><<<dim3(6,rows),256,0,st>>>(x,y,lut);
    else act<false><<<dim3(6,rows),256,0,st>>>(x,y,lut);
    return hipGetLastError();
}
