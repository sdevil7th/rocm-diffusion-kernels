#include <hip/hip_runtime.h>
// Every 32 output columns start 64 products later. Bring columns into
// phase before the shared middle interval, then finish each wrapped sum.
template<int M,int N,int R,int C,int T,int V,int AP,int BP>
__global__ void pv(const float*__restrict__ X,const float*__restrict__ W,unsigned short*__restrict__ Y,int L){
 constexpr int NT=M*N/(R*C), WN=N/C, H=M/R;
 constexpr int span=64*(N/32-1);
 int tx=threadIdx.x, b=blockIdx.z;
 int r0=blockIdx.y*M,c0=blockIdx.x*N;
 int tr=tx/WN,tc=tx%WN*C;
 X+=b*L*L;W+=b*L*256;Y+=(b/18)*L*4608+(b%18)*256;
 __shared__ float A[T][M+AP],B[T][N+BP];
 float acc[R][C]={};
 const int end=L-L%8;
 const int lo=c0*2,hi=lo+span;
 constexpr int NA=(M*T+NT-1)/NT,NB=(N*T+NT-1)/NT;
 float a0[NA],b0[NB];
 for(int step=0;step<end+span+T;step+=T){
  if(step!=0){
   #pragma unroll
   for(int j=0;j<NA;++j){
    int i=tx+j*NT;
    if(i<M*T)A[i%T][i/T]=a0[j];
   }
   #pragma unroll
   for(int j=0;j<NB;++j){
    int i=tx+j*NT;
    if(i<N*T)B[i/N][i%N]=b0[j];
   }
  }
  int k=step+lo;
  if(k>=end)k-=end;
  #pragma unroll
  for(int j=0;j<NA;++j){
   int i=tx+j*NT,r=i/T,d=i%T;
   int z=k+d;if(z>=end)z-=end;
   a0[j]=(i<M*T && r0+r<L)?X[(r0+r)*L+z]:0.f;
  }
  #pragma unroll
  for(int j=0;j<NB;++j){
   int i=tx+j*NT,col=i%N,d=i/N,z=k+d;if(z>=end)z-=end;
   int delay=(col/32)*64;
   b0[j]=(i<N*T && step+d>=delay && step+d<end+delay)?W[z*256+c0+col]:0.f;
  }
  if(step==0)continue;
  __syncthreads();
  #pragma unroll
  for(int t=0;t<T;t++){
   float a[R],w[C];
   #pragma unroll
   for(int i=0;i<R;i++)a[i]=A[t][tr*V+(i%V)+H*V*(i/V)];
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
  int m=r0+tr*V+(i%V)+H*V*(i/V);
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
#define RUN(j,M,N,R,C,T,V,AP,BP) case j:pv<M,N,R,C,T,V,AP,BP><<<dim3(256/N,(L+M-1)/M,b),M*N/R/C,0,s>>>(x,v,y,L);break
extern "C" int launch(int id,int b,int L,float*x,float*v,unsigned short*y,hipStream_t s){
 switch(id){
 RUN(0,192,128,12,4,16,2,2,4);
 RUN(1,192,128,12,4,16,2,2,0);
 RUN(2,192,128,12,4,16,2,0,0);
 RUN(3,192,128,12,4,16,2,4,0);
 RUN(4,192,128,12,4,32,2,4,4);
 RUN(5,192,128,12,4,32,2,2,0);
 RUN(6,128,128,16,4,16,2,2,4);
 RUN(7,128,128,16,4,16,2,2,0);
 RUN(8,128,128,16,4,16,2,0,0);
 RUN(9,128,128,16,4,16,2,4,0);
 RUN(10,128,128,16,4,32,2,4,4);
 RUN(11,128,128,16,4,32,2,2,0);
 RUN(12,160,128,20,4,16,2,2,4);
 RUN(13,160,128,20,4,16,2,2,0);
 RUN(14,160,128,20,4,16,2,0,0);
 RUN(15,160,128,20,4,16,2,4,0);
 RUN(16,160,128,20,4,32,2,4,4);
 RUN(17,160,128,20,4,32,2,2,0);
 RUN(18,112,128,14,4,16,2,2,4);
 RUN(19,112,128,14,4,16,2,2,0);
 RUN(20,112,128,14,4,16,2,0,0);
 RUN(21,112,128,14,4,16,2,4,0);
 RUN(22,112,128,14,4,32,2,4,4);
 RUN(23,112,128,14,4,32,2,2,0);
 RUN(24,144,128,12,4,16,2,2,4);
 RUN(25,144,128,12,4,16,2,2,0);
 RUN(26,144,128,12,4,16,2,0,0);
 RUN(27,144,128,12,4,16,2,4,0);
 RUN(28,144,128,12,4,32,2,4,4);
 RUN(29,144,128,12,4,32,2,2,0);
 RUN(30,96,128,12,4,16,2,2,4);
 RUN(31,96,128,12,4,16,2,2,0);
 RUN(32,96,128,12,4,16,2,0,0);
 RUN(33,96,128,12,4,16,2,4,0);
 RUN(34,96,128,12,4,32,2,4,4);
 RUN(35,96,128,12,4,32,2,2,0);
 default:return -1;
 }
 return hipGetLastError();
}

