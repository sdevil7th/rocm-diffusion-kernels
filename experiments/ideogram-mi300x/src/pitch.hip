#include "wave_rms.hip"

__device__ inline float bf(float x) {return decode(encode(x));}
__global__ void rope(const Vec* __restrict__ x,const Vec* __restrict__ qw,const Vec* __restrict__ kw,
 const Vec* __restrict__ cos,const Vec* __restrict__ sin, Vec* __restrict__ q, Vec* __restrict__ k,Vec* __restrict__ v,float eps,int L,int P,int pitch) {
    x+=blockIdx.y*L*3456; q+=blockIdx.y*P*1152; k+=blockIdx.y*L*1152;
    cos+=blockIdx.y*L*64; sin+=blockIdx.y*L*64;
    const int row=(blockDim.x*blockIdx.x+threadIdx.x)/64, lane=threadIdx.x%64;
    const bool iskey=row>=P*18;
    const int pos=iskey?row-P*18:row;
    const int token=pos/18,head=pos%18;
    if(iskey && token>=L)return;
    if(token>=L){q[pos*64+lane]=Vec{};return;}
    const int slot=head*pitch+token;
    if(iskey)v[slot*64+lane]=x[(token*54+36+head)*64+lane];
    Vec val=x[((token*54+(iskey?18:0)+head)*64)+lane];
    Vec w=(iskey?kw:qw)[lane],c=cos[token*64+lane],t=sin[token*64+lane],out;
    float sum=0.f;
    #pragma unroll
    for(int j=0;j<4;j++){float f=decode(val[j]);sum+=f*f;}
    #pragma unroll
    for(int offset=1;offset<64;offset*=2) sum+=__shfl_xor(sum,offset,64);
    float inv=::rsqrt(double(sum*(1.f/256)+eps));
    #pragma unroll
    for(int j=0;j<4;j++){
        float a=bf(bf(decode(val[j])*inv)*decode(w[j]));
        float b=__shfl_xor(a,32,64);
        out[j]=encode(bf(a*decode(c[j]))+bf((lane<32?-b:b)*decode(t[j])));
    }

    constexpr int z=1;
    int dest=lane/(4*z)*(4*z) + ((lane/z)%2)*(2*z) + ((lane/(2*z))%2)*z + lane%z;
    (iskey?k:q)[(iskey?slot:pos)*64+dest]=out;

}
extern "C" int pitched(const Vec*x,const Vec*qw,const Vec*kw,const Vec*c,const Vec*t,Vec*q,Vec*k,Vec*v,float eps,int L,int pitch,hipStream_t stream){
    if(L<4136||L>4139||pitch<L||pitch>4608)return -1;
    rope<<<((4224+L)*18+3)/4,256,0,stream>>>(x,qw,kw,c,t,q,k,v,eps,L,4224,pitch);
    return hipGetLastError();
}
