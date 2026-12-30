#include <hip/hip_runtime.h>
using H=unsigned short;
__device__ __forceinline__ float fp(H x){return __uint_as_float((unsigned)x<<16);}
__device__ __forceinline__ H bf(float x) {
    unsigned u=__float_as_uint(x);
    return (u+0x7fff+((u>>16)&1))>>16;
}
template<int Threads, bool Add>
__global__ void norm(const H*__restrict__ x,const H*__restrict__ w,const H*__restrict__ m,
                      const H*__restrict__ r,H*__restrict__ y,float eps,int L,int pitch){
    constexpr int V=256/Threads;
    constexpr int Waves=Threads/64;
    using Vec=H __attribute__((ext_vector_type(V)));
    const int lane=threadIdx.x;
    const int row=blockIdx.x+blockIdx.y*L;
    const int base=row*4608;
    auto X=reinterpret_cast<const Vec*>(x+base);
    auto M=reinterpret_cast<const Vec*>(m+4608*blockIdx.y);
    auto W=reinterpret_cast<const Vec*>(w);
    auto Y=reinterpret_cast<Vec*>(y+row*(Add?4608:pitch));
    Vec a[18];
    float sums[V]={};
    #pragma unroll
    for(int i=0;i<18;i++){
        Vec val=X[lane+i*Threads];
        a[i]=val;
        #pragma unroll
        for(int k=0;k<V;k++){float t=fp(val[k]);sums[k]+=t*t;}
    }
    float s=sums[0];
    if constexpr(V==4)s+=sums[1],s+=sums[2],s+=sums[3];
    if constexpr(V==2){
        float b=__shfl_xor(s,1),d=__shfl_xor(sums[1],1);
        s=(s+sums[1])+b+d;
    }
    if constexpr(V==1){
        float b=__shfl_xor(s,1);
        s=s+b+__shfl_xor(s,2)+__shfl_xor(s,3);
    }
#if defined(CHECK_RDNA)
    // EVO validation only. Reconstruct a 64-lane group's final cross-half sum.
    #pragma unroll
    for(int k=4/V;k<32;k*=2)s+=__shfl_xor(s,k);
    __shared__ float half_wave[Threads/32];
    if(!(lane%32))half_wave[lane/32]=s;
    __syncthreads();
    s=half_wave[2*(lane/64)]+half_wave[2*(lane/64)+1];
#else
    #pragma unroll
    for(int k=4/V;k<64;k*=2)s+=__shfl_xor(s,k);
#endif
    if constexpr(Waves>1){
        __shared__ float ag[Waves];
        if(!(lane%64))ag[lane/64]=s;
        __syncthreads();
        s=ag[0]+ag[1];
        if constexpr(Waves==4)s+=ag[2]+ag[3];
    }
    float inv=::rsqrt(double(s*(1.f/4608)+eps));
    #pragma unroll
    for(int i=0;i<18;i++){
        int j=lane+i*Threads;
        Vec weight=W[j], mul=M[j],res={},out;
        if constexpr(Add)res=reinterpret_cast<const Vec*>(r+base)[j];
        #pragma unroll
        for(int k=0;k<V;k++){
            float v=fp(bf(fp(bf(fp(a[i][k])*inv))*fp(weight[k])))*fp(mul[k]);
            if constexpr(Add)v=fp(res[k])+fp(bf(v));
            out[k]=bf(v);
        }
        Y[j]=out;
    }
}
extern "C" int launch(const H*x,const H*w,const H*m,const H*r,H*y,float eps,int B,int L,int T,hipStream_t stream){
    #define RUN(N) if(T==N){if(r)norm<N,true><<<dim3(L,B),N,0,stream>>>(x,w,m,r,y,eps,L,4608);else norm<N,false><<<dim3(L,B),N,0,stream>>>(x,w,m,r,y,eps,L,4608);}
    RUN(64)
    RUN(128)
    RUN(256)
    return hipGetLastError();
}
