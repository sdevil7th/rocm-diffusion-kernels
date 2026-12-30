#include <hip/hip_runtime.h>
// Every 32 output columns start 64 products later. Bring columns into
// phase before the shared middle interval, then finish each wrapped sum.
template<int M,int N,int R,int C,int T>
__global__ void pv(const float*__restrict__ X,const float*__restrict__ W,unsigned short*__restrict__ Y,int L){
 constexpr int NT=M*N/(R*C), WN=N/C, H=M/R;
 constexpr int span=64*(N/32-1);
 int tx=threadIdx.x, b=blockIdx.z;
 int r0=blockIdx.y*M,c0=blockIdx.x*N;
 int tr=tx/WN,tc=tx%WN*C;
 X+=b*L*L;W+=b*L*256;Y+=(b/18)*L*4608+(b%18)*256;
 __shared__ float A[T][M+4],B[T][N+4];
 float acc[R][C]={};
 const int end=L-L%8;
 const int lo=c0*2,hi=lo+span;
 for(int step=0;step<end+span;step+=T){
  int k=step+lo;
  if(k>=end)k-=end;
  #pragma unroll
  for(int i=tx;i<M*T;i+=NT){
   int r=i/T,d=i%T;
   int z=k+d;if(z>=end)z-=end;
   A[d][r]=(r0+r<L)?X[(r0+r)*L+z]:0.f;
  }
  #pragma unroll
  for(int i=tx;i<N*T;i+=NT){
   int col=i%N,d=i/N,z=k+d;if(z>=end)z-=end;
   int delay=(col/32)*64;
   B[d][col]=(step+d>=delay && step+d<end+delay)?W[z*256+c0+col]:0.f;
  }
  __syncthreads();
  #pragma unroll
  for(int t=0;t<T;t++){
   float a[R],w[C];
   #pragma unroll
   for(int i=0;i<R;i++)a[i]=A[t][tr+H*i];
   #pragma unroll
   for(int j=0;j<C;j++)w[j]=B[t][tc+j];
   #pragma unroll
   for(int i=0;i<R;i++)
    #pragma unroll
    for(int j=0;j<C;j++)acc[i][j]=__builtin_fmaf(a[i],w[j],acc[i][j]);
  }
  __syncthreads();
 }
 #pragma unroll
 for(int i=0;i<R;i++){
  int m=r0+tr+H*i;
  if(m<L){
   #pragma unroll
   for(int j=0;j<C;j++){
    int n=c0+tc+j;
    float z=acc[i][j];
    for(int t=end;t<L;++t)z=__builtin_fmaf(X[m*L+t],W[t*256+n],z);
    unsigned u=__float_as_uint(z);Y[m*4608+n]=(u+0x7fff+((u>>16)&1))>>16;
   }
  }
 }
}
#define RUN(j,M,N,R,C,T) case j:pv<M,N,R,C,T><<<dim3(256/N,(L+M-1)/M,b),M*N/R/C,0,s>>>(x,v,y,L);break
extern "C" int launch(int id,int b,int L,float*x,float*v,unsigned short*y,hipStream_t s){
 switch(id){
 RUN(0,128,128,8,4,8);RUN(1,128,128,8,4,16);RUN(2,128,128,8,4,4);
 RUN(3,128,64,8,4,16);RUN(4,128,128,4,8,8);RUN(5,128,128,4,8,16);
 RUN(6,128,128,4,4,8);RUN(7,128,64,8,4,32);RUN(8,128,128,8,4,32);
 RUN(9,128,64,4,4,8);RUN(10,256,64,8,4,8);RUN(11,256,64,8,4,16);
 RUN(12,64,128,4,4,16);RUN(13,256,128,8,8,8);RUN(14,128,128,8,8,8);
 default:return -1;
 }
 return hipGetLastError();
}
