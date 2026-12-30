#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
// Cache one descriptor per shape. Stream-serial use only.
struct Plan {
int available=0;
hipblasLtHandle_t h=nullptr;
hipblasLtMatmulDesc_t d=nullptr;
hipblasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
hipblasLtMatmulPreference_t pref=nullptr;
hipblasLtMatmulHeuristicResult_t options[32];
static constexpr size_t scratch=64*1024*1024;
#define CHECK(x) do{auto rc=(x);if(rc)return -100*__LINE__-int(rc);}while(false)
void release_lt(){
    if(!h)return;
    if(pref)hipblasLtMatmulPreferenceDestroy(pref);
    if(a)hipblasLtMatrixLayoutDestroy(a);
    if(b)hipblasLtMatrixLayoutDestroy(b);
    if(c)hipblasLtMatrixLayoutDestroy(c);
    if(d)hipblasLtMatmulDescDestroy(d);
    hipblasLtDestroy(h);h=nullptr;
}
int prepare(int m,int n,int k,void *sa,void *sb,int swizzle,int gap){
    if(gap<0||gap>512||gap%8)return -10;
    CHECK(hipblasLtCreate(&h));
    CHECK(hipblasLtMatmulDescCreate(&d,HIPBLAS_COMPUTE_32F,HIP_R_32F));
    int trans=HIPBLAS_OP_T;
    CHECK(hipblasLtMatmulDescSetAttribute(d,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));

    CHECK(hipblasLtMatrixLayoutCreate(&a,HIP_R_16BF,k,n,k));
    CHECK(hipblasLtMatrixLayoutCreate(&b,HIP_R_16BF,k,m,k+gap));
    CHECK(hipblasLtMatrixLayoutCreate(&c,HIP_R_16BF,n,m,n));
    if(swizzle&1){
        int order=HIPBLASLT_ORDER_COL16_4R8;
        CHECK(hipblasLtMatrixLayoutSetAttribute(a,HIPBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order)));
    }
    if(swizzle&2){
        int order=HIPBLASLT_ORDER_COL16_4R8;
        CHECK(hipblasLtMatrixLayoutSetAttribute(b,HIPBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order)));
    }
    CHECK(hipblasLtMatmulPreferenceCreate(&pref));
    CHECK(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&scratch,sizeof(scratch)));
    int count=0;
    CHECK(hipblasLtMatmulAlgoGetHeuristic(h,d,a,b,c,c,pref,32,options,&count));
    return count;
}
int apply_lt(int id,void*w,void*x,void*y,void*buf,hipStream_t stream,void*sa,void*sb){
    float alpha=1,beta=0;
    return hipblasLtMatmul(h,d,&alpha,w,a,x,b,&beta,y,c,y,c,&options[id].algo,buf,scratch,stream);
}
};
extern "C" Plan* create_plan(int m,int n,int k,int packed,int id){
    auto p=new Plan();
    int count=p->prepare(m,n,k,nullptr,nullptr,packed,0);p->available=count;
    if(id<0||id>=count){p->release_lt();delete p;return nullptr;}
    return p;
}
extern "C" int execute(Plan*p,int id,void*w,void*x,void*y,void*buf,hipStream_t st,void*sa,void*sb){
    return p->apply_lt(id,w,x,y,buf,st,sa,sb);
}
extern "C" void destroy(Plan*p){p->release_lt();delete p;}
extern "C" int variants(Plan* p){return p->available;}
