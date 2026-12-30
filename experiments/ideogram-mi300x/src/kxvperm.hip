// MI300X Ideogram 4.6. Keep PyTorch's wave reduction and BF16 rounding points.
#include "wave_rms.hip"

__device__ inline float bf(float x) {return decode(encode(x));}
template<bool Add>
__global__ void modulate(const Vec* __restrict__ x,const Vec* __restrict__ w,
    const Vec* __restrict__ scale,const Vec* __restrict__ res,Vec* __restrict__ y,float eps,int L) {
    const int slice=blockIdx.y*L*1152;
    x+=slice; y+=slice; scale+=blockIdx.y*1152;
    if(Add)res+=slice;
    int row=(blockDim.x*blockIdx.x+threadIdx.x)/64, lane=threadIdx.x%64;
    if(row>=L) return;
    constexpr int N=4608;
    const int base=row*(N/4)+lane;
    Vec data[18];
    float sums[4]={};
    #pragma unroll
    for(int i=0;i<18;i++){
        Vec a=x[base+i*64];
        data[i]=a;
        #pragma unroll
        for(int j=0;j<4;j++){
            float f=decode(a[j]);
            sums[j]+=f*f;
        }
    }
    float s=sums[0]+sums[1]+sums[2]+sums[3];
    #pragma unroll
    for(int offset=1;offset<64;offset*=2) s+=__shfl_xor(s,offset,64);
    float inv=::rsqrt(double(s*(1.f/N)+eps));
    #pragma unroll
    for(int i=0;i<18;i++) {
        int col=i*64+lane;
        Vec weight=w[col], m=scale[col],r={},out;
        if(Add) r=res[base+i*64];
        #pragma unroll
        for(int j=0;j<4;j++){
            float z=bf(bf(decode(data[i][j])*inv)*decode(weight[j]))*decode(m[j]);
            if(Add) z=decode(r[j])+bf(z);
            out[j]=encode(z);
        }
        y[base+i*64]=out;
    }
}

__global__ void rope(const Vec* __restrict__ x,const Vec* __restrict__ qw,const Vec* __restrict__ kw,
 const Vec* __restrict__ cos,const Vec* __restrict__ sin, Vec* __restrict__ q, Vec* __restrict__ k,Vec* __restrict__ v,float eps,int L,int P) {
    x+=blockIdx.y*L*3456; q+=blockIdx.y*P*1152; k+=blockIdx.y*L*1152;
    cos+=blockIdx.y*L*64; sin+=blockIdx.y*L*64;
    const int row=(blockDim.x*blockIdx.x+threadIdx.x)/64, lane=threadIdx.x%64;
    const bool iskey=row>=P*18;
    const int pos=iskey?row-P*18:row;
    const int token=pos/18,head=pos%18;
    if(iskey && token>=L)return;
    if(token>=L){q[pos*64+lane]=Vec{};return;}
    if(iskey)v[(blockIdx.y*L*18+pos)*64+lane]=x[(token*54+36+head)*64+lane];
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
    (iskey?k:q)[pos*64+dest]=out;

}
extern "C" int mod(const Vec*x,const Vec*w,const Vec*m,const Vec*r,Vec*y,float eps,int B,int L,hipStream_t stream){
    if(r) modulate<true><<<dim3((L+3)/4,B),256,0,stream>>>(x,w,m,r,y,eps,L);
    else modulate<false><<<dim3((L+3)/4,B),256,0,stream>>>(x,w,m,r,y,eps,L);
    return hipGetLastError();
}
extern "C" int rotate(const Vec*x,const Vec*qw,const Vec*kw,const Vec*c,const Vec*t,Vec*q,Vec*k,Vec*v,float eps,int B,int L,int P,hipStream_t stream){
    rope<<<dim3(((P+L)*18+3)/4,B),256,0,stream>>>(x,qw,kw,c,t,q,k,v,eps,L,P);
    return hipGetLastError();
}
