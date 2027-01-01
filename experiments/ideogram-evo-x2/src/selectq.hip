#include <hip/hip_runtime.h>
using V4=float __attribute__((ext_vector_type(4)));
using b16=unsigned short;
// Matrix A [M,K] and matrix B [N,K] or [K,N]. Preserve the reference's
// 32-column panels, 64-wide stagger and trailing scalar accumulation.
template<bool QK,int R,int C,int T,int M0,int N0,bool BF,int V,int section>
__global__ void mul(const float* __restrict__ A,const float* __restrict__ B,void* __restrict__ out,int L) {
 constexpr int NT=(N0/C)*(M0/R);
 constexpr int W=N0/C;
 const int m0=blockIdx.y*M0,n0=(section==2 ? 4096 : 0)+(blockIdx.x/4)*(N0*4)+(blockIdx.x%4)*32,b=blockIdx.z,tid=threadIdx.x;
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
   if(section!=1 && n>=N)continue;
   float z=acc[i][j];
   if(!QK)for(int t=len;t<K;t++)z=__builtin_fmaf(A[m*K+t],B[t*N+n],z);
   int ind=(b*M+m)*N+n;
   if(BF){unsigned u=__float_as_uint(z);((b16*)out)[ind]=(u+0x7fff+((u>>16)&1))>>16;}
   else ((float*)out)[ind]=z;
  }
 }
}
// First 4096 columns use complete panels. Keep the staggered order of
// products in each 32-column group, even in the last two small groups.
#define TILE(M,N,R,T,V,X,S) mul<true,R,4,T,M,N,false,V,S><<<dim3(X,(L+M-1)/M,b),M*N/(R*4),0,s>>>(a,w,o,L)
#define FULL(j,M,N,R,T,V) case j:TILE(M,N,R,T,V,4096/N,1);break
extern "C" int launch(int op,int id,int b,int L,float*a,float*w,void*o,hipStream_t s){
 if(op || (b!=18 && b!=36) || (L!=4136 && L!=4137 && L!=4139))return -1;
 switch(id){
 FULL(0,192,128,12,32,4);
 FULL(1,192,128,12,32,2);
 FULL(2,96,64,12,16,2);
 FULL(3,128,128,16,32,2);
 FULL(4,128,128,16,32,4);
 FULL(5,128,128,16,16,4);
 FULL(6,128,128,8,16,2);
 FULL(7,96,128,12,32,4);
 FULL(9,128,64,8,16,2);
 FULL(10,128,128,16,16,2);
 FULL(11,96,64,12,16,4);
 FULL(12,192,128,12,32,1);
 FULL(15,128,64,16,16,2);
 default:return -2;
 }
 hipError_t err=hipGetLastError();
 if(err!=hipSuccess) return err;
 TILE(128,32,8,16,2,2,2);
 return hipGetLastError();
}
