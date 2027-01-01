#include <hip/hip_runtime.h>
using V4=float __attribute__((ext_vector_type(4)));
using b16=unsigned short;
// Matrix A [M,K] and matrix B [N,K] or [K,N]. Preserve the reference's
// 32-column panels, 64-wide stagger and trailing scalar accumulation.
template<bool QK,int R,int C,int T,int M0,int N0,bool BF,int V,int section,int PA=4,int PB=4,int DV=4>
__global__ void mul(const float* __restrict__ A,const float* __restrict__ B,void* __restrict__ out,int L) {
 constexpr int NT=(N0/C)*(M0/R);
 constexpr int W=N0/C;
 const int m0=blockIdx.y*M0,n0=(section==2 ? 4096 : 0)+(blockIdx.x/4)*(N0*4)+(blockIdx.x%4)*32,b=blockIdx.z,tid=threadIdx.x;
 const int K=QK?256:L, M=L, N=QK?L:256;
 A+=b*M*K;B+=b*N*K;
 int len=256;
 int offset=(QK?(blockIdx.x&3):blockIdx.x)*64;
 __shared__ float sa[T][M0+PA];
 __shared__ float sb[T][N0+PB];
 float acc[R][C]={};
 const int r0=tid/W,c0=(tid%W)*DV;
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
   b0[j]=(i<N0*T && (section==1 || col<N))?*(const V4*)(B+col*K+k+d):V4{};
  }
  if(l==0)continue;
  __syncthreads();
  #pragma unroll
  for(int t=0;t<T;t++){
   float aa[R],bb[C];
   #pragma unroll
   for(int i=0;i<R;i++)aa[i]=sa[t][r0*V+(i%V)+V*(i/V)*(M0/R)];
   #pragma unroll
   for(int j=0;j<C;j++)bb[j]=sb[t][c0+j%DV+(j/DV)*DV*W];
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
   int cj=c0+j%DV+(j/DV)*DV*W;int n=n0+cj%32+(cj/32)*128;
   if(section!=1 && n>=N)continue;
   float z=acc[i][j];
   if(!QK)for(int t=len;t<K;t++)z=__builtin_fmaf(A[m*K+t],B[t*N+n],z);
   int ind=(b*M+m)*N+n;
   if(BF){unsigned u=__float_as_uint(z);((b16*)out)[ind]=(u+0x7fff+((u>>16)&1))>>16;}
   else ((float*)out)[ind]=z;
  }
 }
}

#define RUN(i,R,C,T,M,N,V,PA,PB,DV) case i:mul<true,R,C,T,M,N,false,V,1,PA,PB,DV><<<dim3(4096/N,(L+M-1)/M,b),M*N/(R*C),0,s>>>(a,w,o,L);break
extern "C" int launch(int id,int b,int L,float*a,float*w,void*o,hipStream_t s){
 if(L<4136||L>4139)return -1;
 switch(id){
 RUN(0,8,8,16,128,128,4,4,4,4);
 RUN(1,8,8,16,128,128,4,4,4,8);
 RUN(2,8,8,16,128,128,4,2,0,8);
 RUN(3,8,8,32,128,128,2,4,4,4);
 RUN(4,8,8,32,128,128,2,2,0,4);
 RUN(5,8,8,32,128,128,2,4,4,8);
 RUN(6,8,8,32,128,128,4,4,4,2);
 RUN(7,8,8,16,128,256,4,4,4,4);
 RUN(8,8,8,16,128,256,2,4,4,8);
 RUN(9,8,8,32,128,256,4,4,4,4);
 RUN(10,8,8,32,128,256,2,4,4,8);
 RUN(11,8,8,16,256,128,4,4,4,4);
 RUN(12,8,8,16,256,128,2,4,4,8);
 RUN(13,8,8,32,256,128,4,4,4,4);
 RUN(14,8,8,32,256,128,2,4,4,8);
 RUN(15,16,4,16,128,128,4,4,4,4);
 RUN(16,16,4,16,128,128,4,2,0,4);
 RUN(17,16,4,32,128,128,2,4,4,4);
 RUN(18,16,4,32,128,128,2,2,0,4);
 RUN(19,16,4,32,128,128,4,4,4,2);
 RUN(20,16,4,16,128,256,4,4,4,4);
 RUN(21,16,4,32,128,256,4,4,4,4);
 RUN(22,12,4,32,96,128,4,4,4,4);
 RUN(23,12,4,32,192,128,4,4,4,4);
 RUN(24,16,4,16,256,128,4,4,4,4);
 RUN(25,16,4,32,256,128,4,4,4,4);
 RUN(26,8,4,16,128,128,4,4,4,4);
 RUN(27,8,4,32,128,128,4,4,4,4);
 RUN(28,8,8,16,64,128,4,4,4,4);
 RUN(29,8,8,16,64,128,4,4,4,8);
 RUN(30,8,8,16,64,128,4,2,0,8);
 RUN(31,8,8,32,64,128,2,4,4,4);
 RUN(32,8,8,32,64,128,2,2,0,4);
 RUN(33,8,8,32,64,128,2,4,4,8);
 RUN(34,8,8,32,64,128,4,4,4,2);
 RUN(35,8,8,16,128,64,4,4,4,4);
 RUN(36,8,8,16,128,64,4,4,4,8);
 RUN(37,8,8,16,128,64,4,2,0,8);
 RUN(38,8,8,32,128,64,2,4,4,4);
 RUN(39,8,8,32,128,64,2,2,0,4);
 RUN(40,8,8,32,128,64,2,4,4,8);
 RUN(41,8,8,32,128,64,4,4,4,2);
 RUN(42,4,16,16,128,128,4,4,4,4);
 RUN(43,4,16,16,128,128,4,4,4,16);
 RUN(44,4,16,16,128,128,4,2,0,16);
 RUN(45,4,16,32,128,128,2,4,4,4);
 RUN(46,4,16,32,128,128,2,2,0,4);
 RUN(47,4,16,32,128,128,2,4,4,16);
 RUN(48,4,16,32,128,128,4,4,4,2);
 RUN(49,16,8,16,128,128,4,4,4,4);
 RUN(50,16,8,32,128,128,4,4,4,4);
 RUN(51,6,8,32,96,128,2,2,0,4);
 RUN(52,10,8,32,160,128,2,4,4,4);
 RUN(53,12,8,16,96,128,4,4,4,4);
 RUN(54,12,8,32,96,128,4,4,4,4);
 default:return -1;
 }
 mul<true,8,4,16,128,32,false,2,2><<<dim3(2,(L+127)/128,b),128,0,s>>>(a,w,o,L);
 return hipGetLastError();
}
