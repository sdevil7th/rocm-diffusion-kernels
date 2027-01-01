#include <hip/hip_runtime.h>
// Every 32 output columns start 64 products later. Bring columns into
// phase before the shared middle interval, then finish each wrapped sum.
template<int M,int N,int R,int C,int T,int V,int AP,int BP,int DV>
__global__ void pv(const float*__restrict__ X,const float*__restrict__ W,unsigned short*__restrict__ Y,int L){
 constexpr int NT=M*N/(R*C), WN=N/C, H=M/R;
 constexpr int span=64*(N/32-1);
 int tx=threadIdx.x, b=blockIdx.z;
 int r0=blockIdx.y*M,c0=blockIdx.x*N;
 int tr=tx/WN,tc=tx%WN*DV;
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
   for(int j=0;j<C;j++)w[j]=B[t][tc+j%DV+(j/DV)*DV*WN];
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
    int n=c0+tc+j%DV+(j/DV)*DV*WN;
    float z=acc[i][j];
    for(int t=end;t<L;++t)z=__builtin_fmaf(X[m*L+t],W[t*256+n],z);
    unsigned u=__float_as_uint(z);Y[m*4608+n]=(u+0x7fff+((u>>16)&1))>>16;
   }
  }
 }
}

#define RUN(i,R,C,T,M,N,V,PA,PB,DV) case i:pv<M,N,R,C,T,V,PA,PB,DV><<<dim3(256/N,(L+M-1)/M,b),M*N/(R*C),0,s>>>(x,v,y,L);break
extern "C" int launch(int id,int b,int L,float*x,float*v,unsigned short*y,hipStream_t s){
 if(L<4136||L>4139)return -1;
 switch(id){
 RUN(0,8,8,16,128,128,2,4,4,4);
 RUN(1,8,8,16,128,128,2,2,0,4);
 RUN(2,8,8,16,128,128,2,4,4,8);
 RUN(3,8,8,16,128,128,4,4,4,2);
 RUN(4,8,8,32,128,128,4,4,4,4);
 RUN(5,8,8,32,128,128,4,4,4,8);
 RUN(6,8,8,32,128,128,4,2,0,8);
 RUN(7,8,8,16,128,256,2,4,4,4);
 RUN(8,8,8,16,128,256,4,4,4,8);
 RUN(9,8,8,32,128,256,2,4,4,4);
 RUN(10,8,8,32,128,256,4,4,4,8);
 RUN(11,8,8,16,256,128,2,4,4,4);
 RUN(12,8,8,16,256,128,4,4,4,8);
 RUN(13,8,8,32,256,128,2,4,4,4);
 RUN(14,8,8,32,256,128,4,4,4,8);
 RUN(15,16,4,16,128,128,2,4,4,4);
 RUN(16,16,4,16,128,128,2,2,0,4);
 RUN(17,16,4,16,128,128,4,4,4,2);
 RUN(18,16,4,32,128,128,4,4,4,4);
 RUN(19,16,4,32,128,128,4,2,0,4);
 RUN(20,16,4,16,128,256,2,4,4,4);
 RUN(21,16,4,32,128,256,2,4,4,4);
 RUN(22,12,4,16,96,128,2,4,4,4);
 RUN(23,12,4,32,96,128,2,4,4,4);
 RUN(24,12,4,16,192,128,2,4,4,4);
 RUN(25,12,4,32,192,128,2,4,4,4);
 RUN(26,16,4,16,256,128,2,4,4,4);
 RUN(27,16,4,32,256,128,2,4,4,4);
 RUN(28,8,4,16,128,128,2,4,4,4);
 RUN(29,8,4,32,128,128,2,4,4,4);
 RUN(30,8,8,16,64,128,2,4,4,4);
 RUN(31,8,8,16,64,128,2,2,0,4);
 RUN(32,8,8,16,64,128,2,4,4,8);
 RUN(33,8,8,16,64,128,4,4,4,2);
 RUN(34,8,8,32,64,128,4,4,4,4);
 RUN(35,8,8,32,64,128,4,4,4,8);
 RUN(36,8,8,32,64,128,4,2,0,8);
 RUN(37,8,8,16,128,64,2,4,4,4);
 RUN(38,8,8,16,128,64,2,2,0,4);
 RUN(39,8,8,16,128,64,2,4,4,8);
 RUN(40,8,8,16,128,64,4,4,4,2);
 RUN(41,8,8,32,128,64,4,4,4,4);
 RUN(42,8,8,32,128,64,4,4,4,8);
 RUN(43,8,8,32,128,64,4,2,0,8);
 RUN(44,4,16,16,128,128,2,4,4,4);
 RUN(45,4,16,16,128,128,2,2,0,4);
 RUN(46,4,16,16,128,128,2,4,4,16);
 RUN(47,4,16,16,128,128,4,4,4,2);
 RUN(48,4,16,32,128,128,4,4,4,4);
 RUN(49,4,16,32,128,128,4,4,4,16);
 RUN(50,4,16,32,128,128,4,2,0,16);
 RUN(51,16,8,16,128,128,2,4,4,4);
 RUN(52,16,8,32,128,128,2,4,4,4);
 RUN(53,6,8,16,96,128,2,4,4,4);
 RUN(54,6,8,16,96,128,2,4,4,8);
 RUN(55,6,8,32,96,128,2,2,0,4);
 RUN(56,14,4,16,112,128,2,4,4,4);
 RUN(57,10,4,16,160,128,2,4,4,4);
 RUN(58,10,8,16,160,128,2,4,4,4);
 RUN(59,12,8,16,96,128,2,4,4,4);
 RUN(60,12,8,32,96,128,2,4,4,4);
 default:return -1;
 }
 return hipGetLastError();
}
