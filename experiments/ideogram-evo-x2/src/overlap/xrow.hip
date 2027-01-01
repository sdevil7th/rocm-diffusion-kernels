#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
extern "C" int runroc(int which, int B,int N,int M,int K, int kw, int kx,void*A,void*X,void*Y,hipStream_t stream,int *indices,int*count,int id){
 static rocblas_handle h=nullptr;
 if(!h && rocblas_create_handle(&h))return -1;
 if(rocblas_set_stream(h,stream))return -2;
 float alpha=1.f,beta=0.f;
 auto T=rocblas_operation_transpose, R=rocblas_operation_none;
 auto fp=rocblas_datatype_f32_r,bf=rocblas_datatype_bf16_r;
 auto algo=rocblas_gemm_algo_solution_index;
 if(which==0){
 #define LARGS h,T,R,N,M,K,&alpha,A,bf,kw,X,bf,kx,&beta,Y,bf,N,Y,bf,N,fp,algo
 if(count)return rocblas_gemm_ex_get_solutions(LARGS,0,indices,count);
 return (rocblas_gemm_ex)(LARGS,id,0);
 }else{
 auto a=which==1?T:R;
 int lda=which==1?K:N;
 #define SARGS h,a,R,N,M,K,&alpha,A,fp,lda,N*K,X,fp,K,M*K,&beta,Y,fp,N,N*M,Y,fp,N,N*M,B,fp,algo
 if(count)return rocblas_gemm_strided_batched_ex_get_solutions(SARGS,0,indices,count);
 return (rocblas_gemm_strided_batched_ex)(SARGS,id,0);
 }
}
typedef unsigned short ushort;
template<int S> __global__ void packed(const ushort* x,float *o,int n,int str){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=18*n*256)return;
 int t=j>>8;
 int off=S==2?(t%n)*str+(t/n)*256+(j&255):j;
 float y=__uint_as_float(unsigned(x[off])<<16);
 o[j]=S==1?y*.25f:y;
}
extern "C" void prepare_qkv(void*q,void*k,void*v,void*Q,void*K,void*V,int n,int str,hipStream_t st){
 packed<1><<<n*18,256,0,st>>>((ushort*)q,(float*)Q,n,0);
 packed<1><<<n*18,256,0,st>>>((ushort*)k,(float*)K,n,0);
 if(str==0)packed<0><<<n*18,256,0,st>>>((ushort*)v,(float*)V,n,0);
 else packed<2><<<n*18,256,0,st>>>((ushort*)v,(float*)V,n,str);
}
