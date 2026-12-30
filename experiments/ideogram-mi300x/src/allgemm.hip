// Optional, process-local BF16 algorithm enumeration. Use the current ROCm
// library's solution IDs only. All operations run on the supplied HIP stream.
#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <vector>
#include <set>
#include "gemm.hip"

struct Catalog {
    Plan p{};
    rocblas_handle roc=nullptr;
    int m,n,k,kind,gap=0,pack=1;
    float alpha=1, beta=0;
    std::vector<int> ids;
    std::vector<hipblasLtMatmulAlgo_t> solutions;
    ~Catalog(){
        if(roc) rocblas_destroy_handle(roc);
        if(p.h) p.release_lt();
    }
    int enumerate_lt() {
        auto count=p.prepare(m,n,k,nullptr,nullptr,kind==1?pack:0,gap);
        if(count<0) return count;
        std::vector<hipblasLtMatmulHeuristicResult_t> all;
        using namespace hipblaslt_ext;
        auto rc=getAllAlgos(p.h,GemmType::HIPBLASLT_GEMM,HIPBLAS_OP_T,HIPBLAS_OP_N,
             HIP_R_16BF,HIP_R_16BF,HIP_R_16BF,HIP_R_16BF,HIPBLAS_COMPUTE_32F,all);
        if(rc) return -200-int(rc);
        std::set<int> seen;
        for(auto& item:all) {
            auto candidate=item.algo;
            size_t needed=0;
            if(matmulIsAlgoSupported(p.h,p.d,&alpha,p.a,p.b,&beta,p.c,p.c,candidate,needed)
               || needed>Plan::scratch) continue;
            int id=getIndexFromAlgo(candidate);
            if(id<0 || !seen.insert(id).second)continue;
            ids.push_back(id);
            solutions.push_back(candidate);
        }
        return 0;
    }
    // rocBLAS uses column-major descriptors. Raw weights are [n,k].
    #define ROC_ARGS roc,rocblas_operation_transpose,rocblas_operation_none,n,m,k, &alpha,w,bf,k,x,bf,k,&beta,y,bf,n,y,bf,n,rocblas_datatype_f32_r,rocblas_gemm_algo_solution_index
    int enumerate_roc(void*w,void*x,void*y,hipStream_t st) {
        auto bf=rocblas_datatype_bf16_r;
        if(rocblas_create_handle(&roc) || rocblas_set_stream(roc,st))return -310;
        int size=0;
        if(rocblas_gemm_ex_get_solutions(ROC_ARGS,0,nullptr,&size) || size<=0)return -311;
        ids.resize(size);
        if(rocblas_gemm_ex_get_solutions(ROC_ARGS,0,ids.data(),&size))return -312;
        ids.resize(size);
        return 0;
    }
    int run(int i,void*w,void*x,void*y,void*buf,hipStream_t st) {
        if(i<0 || i>=int(ids.size())) return -313;
        if(kind==2){
            auto bf=rocblas_datatype_bf16_r;
            if(rocblas_set_stream(roc,st)) return -314;
            return (rocblas_gemm_ex)(ROC_ARGS,ids[i],0);
        }
        return hipblasLtMatmul(p.h,p.d,&alpha,w,p.a,x,p.b,&beta,y,p.c,y,p.c,
                               &solutions[i],buf,Plan::scratch,st);
    }
};
extern "C" int catalog(int m,int n,int k,int family,void*w,void*x,void*y,hipStream_t st,Catalog** out) {
    *out=nullptr;
    if(m<=0||n<=0||k<=0||family<0||family>2)return -315;
    auto cat=new Catalog();
    cat->m=m;cat->n=n;cat->k=k;cat->kind=family;
    int rc=family==2?cat->enumerate_roc(w,x,y,st):cat->enumerate_lt();
    if(rc || cat->ids.empty()){delete cat;return rc;}
    *out=cat;
    return int(cat->ids.size());
}
extern "C" int algo_id(Catalog* cat,int i){
    if(!cat||i<0||i>=int(cat->ids.size()))return -1;
    return cat->ids[i];
}
extern "C" int project(Catalog* cat,int i,void*w,void*x,void*y,void*buf,hipStream_t st){
    if(!cat)return -316;
    return cat->run(i,w,x,y,buf,st);
}
extern "C" void close_catalog(Catalog*cat){delete cat;}
