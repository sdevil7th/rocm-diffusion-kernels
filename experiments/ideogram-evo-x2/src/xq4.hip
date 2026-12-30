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
 constexpr int NA=(M0*T+NT-1)/NT,NB=(N0*T+NT-1)/NT;
 V4 a0[NA/4],b0[NB/4];static_assert(NA%4==0 && NB%4==0);
 for(int l=0;l<256+T;l+=T){
  if(l!=0){
   #pragma unroll
   for(int j=0;j<NA/4;++j){
    int i=(tid+j*NT)*4;
    for(int u=0;u<4;u++)sa[(i%T)+u][i/T]=a0[j][u];
   }
   #pragma unroll
   for(int j=0;j<NB/4;++j){
    int i=(tid+j*NT)*4;
    for(int u=0;u<4;u++)sb[(i%T)+u][i/T]=b0[j][u];
   }
  }
  int k=(l+offset)&255;
  #pragma unroll
  for(int j=0;j<NA/4;++j){
   int i=(tid+j*NT)*4,r=i/T,d=i%T;
   a0[j]=(i<M0*T && m0+r<M)?*(const V4*)(A+(m0+r)*K+k+d):V4{};
  }
  #pragma unroll
  for(int j=0;j<NB/4;++j){
   int i=(tid+j*NT)*4,c=i/T,d=i%T;
   int col=n0+c%32+(c/32)*128;
   b0[j]=(i<N0*T && col<N)?*(const V4*)(B+col*K+k+d):V4{};
  }
  if(l==0)continue;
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
 RUN(0,16,4,16,128,128,1);
 RUN(1,16,4,16,128,128,2);
 RUN(2,16,4,16,128,128,4);
 RUN(3,8,4,16,128,128,1);
 RUN(4,8,4,16,128,128,2);
 RUN(5,8,4,16,128,128,4);
 RUN(6,8,8,16,128,128,1);
 RUN(7,8,8,16,128,128,2);
 RUN(8,8,8,16,128,128,4);
 RUN(9,8,4,16,128,64,1);
 RUN(10,8,4,16,128,64,2);
 RUN(11,8,4,16,128,64,4);
 RUN(12,12,4,32,192,128,1);
 RUN(13,12,4,32,192,128,2);
 RUN(14,12,4,32,192,128,4);
 RUN(15,12,4,32,96,128,1);
 RUN(16,12,4,32,96,128,2);
 RUN(17,12,4,32,96,128,4);
 RUN(18,12,4,16,96,64,1);
 RUN(19,12,4,16,96,64,2);
 RUN(20,12,4,16,96,64,4);
 RUN(21,16,4,8,128,128,1);
 RUN(22,16,4,8,128,128,2);
 RUN(23,16,4,8,128,128,4);
 RUN(24,16,4,32,128,128,1);
 RUN(25,16,4,32,128,128,2);
 RUN(26,16,4,32,128,128,4);
 RUN(27,8,4,32,128,128,1);
 RUN(28,8,4,32,128,128,2);
 RUN(29,8,4,32,128,128,4);
 RUN(30,16,4,16,128,64,1);
 RUN(31,16,4,16,128,64,2);
 RUN(32,16,4,16,128,64,4);
 RUN(33,16,4,16,256,128,1);
 RUN(34,16,4,16,256,128,2);
 RUN(35,16,4,16,256,128,4);
 RUN(36,16,4,16,128,256,1);
 RUN(37,16,4,16,128,256,2);
 RUN(38,16,4,16,128,256,4);
 RUN(39,12,4,16,192,64,1);
 RUN(40,12,4,16,192,64,2);
 RUN(41,12,4,16,192,64,4);
 RUN(42,12,8,16,192,128,1);
 RUN(43,12,8,16,192,128,2);
 RUN(44,12,8,16,192,128,4);
 default:return -1;
 }
 return hipGetLastError();
}
extern "C" int launch(int op,int id,int b,int L,float*a,float*w,void*o,hipStream_t s){
 if(op==0)return dispatch<true,false>(id,b,L,a,w,o,s);
 return -1;
}
