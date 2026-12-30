#include <hip/hip_runtime.h>
using V4=float __attribute__((ext_vector_type(4)));
using b16=unsigned short;
// Matrix A [M,K] and matrix B [N,K] or [K,N]. Preserve the reference's
// 32-column panels, 64-wide stagger and trailing scalar accumulation.
template<bool QK,int R,int C,int T,int M0,int N0,bool BF,int V>
__global__ void mul(const float* __restrict__ A,const float* __restrict__ B,void* __restrict__ out,int L) {
 constexpr int NT=(N0/C)*(M0/R);
 constexpr int W=N0/C;
 const int m0=blockIdx.y*M0,n0=(blockIdx.x/4)*(N0*4)+(blockIdx.x%4)*32,b=blockIdx.z,tid=threadIdx.x;
 const int K=QK?256:L, M=L, N=QK?L:256;
 A+=b*M*K;B+=b*N*K;
 int len=256;
 int offset=(QK?(blockIdx.x&3):blockIdx.x)*64;
 __shared__ float sa[T][M0+4];
 __shared__ float sb[T][N0+4];
 float acc[R][C]={};
 const int r0=tid/W,c0=(tid%W)*C;
 for(int l=0;l<256;l+=T){
  int k=(l+offset)&255;
  #pragma unroll
  for(int i=tid;i<M0*T;i+=NT){
   int r=i/T,d=i%T;
   sa[d][r]=(m0+r<M)?A[(m0+r)*K+k+d]:0.f;
  }
  #pragma unroll
  for(int i=tid;i<N0*T;i+=NT){
   int c=QK?i/T:i%32,d=QK?i%T:i/32;
   int col=n0+c%32+(c/32)*128;
   sb[d][c]=(col<N)?B[col*K+k+d]:0.f;
  }
  __syncthreads();
  #pragma unroll
  for(int t=0;t<T;t++){
   float aa[R],bb[C];
   #pragma unroll
   for(int i=0;i<R;i++)aa[i]=sa[t][r0*V+(i%V)+V*(i/V)*(M0/R)];
   #pragma unroll
   for(int j=0;j<C;j++)bb[j]=sb[t][c0+j];
   #pragma unroll
   for(int i=0;i<R;i++)
    #pragma unroll
    for(int j=0;j<C;j++)acc[i][j]=__builtin_fmaf(aa[i],bb[j],acc[i][j]);
  }
  __syncthreads();
 }
 #pragma unroll
 for(int i=0;i<R;i++){
  int m=m0+r0*V+(i%V)+V*(i/V)*(M0/R);
  if(m>=M)continue;
  #pragma unroll
  for(int j=0;j<C;j++){
   int n=n0+c0%32+(c0/32)*128+j;
   if(n>=N)continue;
   float z=acc[i][j];
   if(!QK)for(int t=len;t<K;t++)z=__builtin_fmaf(A[m*K+t],B[t*N+n],z);
   int ind=(b*M+m)*N+n;
   if(BF){unsigned u=__float_as_uint(z);((b16*)out)[ind]=(u+0x7fff+((u>>16)&1))>>16;}
   else ((float*)out)[ind]=z;
  }
 }
}
#define RUN(j,R,C,T,M,N,V) case j:mul<Q,R,C,T,M,N,F,V><<<dim3(((L+4*N-1)/(4*N))*4,(L+M-1)/M,b),M*N/(R*C),0,s>>>(a,w,o,L);break
template<bool Q,bool F> int dispatch(int id,int b,int L,float*a,float*w,void*o,hipStream_t s){
 switch(id){
 RUN(0,8,4,8,128,128,2);
 RUN(1,8,4,8,128,128,4);
 RUN(2,8,4,16,128,128,2);
 RUN(3,8,4,16,128,128,4);
 RUN(4,8,8,8,128,128,2);
 RUN(5,8,8,8,128,128,4);
 RUN(6,8,8,16,128,128,2);
 RUN(7,8,8,16,128,128,4);
 RUN(8,16,4,8,128,128,2);
 RUN(9,16,4,8,128,128,4);
 RUN(10,16,4,16,128,128,2);
 RUN(11,16,4,16,128,128,4);
 RUN(12,8,4,8,128,64,2);
 RUN(13,8,4,8,128,64,4);
 RUN(14,8,4,16,128,64,2);
 RUN(15,8,4,16,128,64,4);
 RUN(16,8,4,8,64,128,2);
 RUN(17,8,4,8,64,128,4);
 RUN(18,8,4,16,64,128,2);
 RUN(19,8,4,16,64,128,4);
 RUN(20,12,4,8,192,128,2);
 RUN(21,12,4,8,192,128,4);
 RUN(22,12,4,16,192,128,2);
 RUN(23,12,4,16,192,128,4);
 RUN(24,12,4,8,192,64,2);
 RUN(25,12,4,8,192,64,4);
 RUN(26,12,4,16,192,64,2);
 RUN(27,12,4,16,192,64,4);
 RUN(28,4,4,8,128,128,2);
 RUN(29,4,4,8,128,128,4);
 RUN(30,4,4,16,128,128,2);
 RUN(31,4,4,16,128,128,4);
 default:return -1;
 }
 return hipGetLastError();
}
extern "C" int launch(int op,int id,int b,int L,float*a,float*w,void*o,hipStream_t s){
 if(op==0)return dispatch<true,false>(id,b,L,a,w,o,s);
 return -1;
}
