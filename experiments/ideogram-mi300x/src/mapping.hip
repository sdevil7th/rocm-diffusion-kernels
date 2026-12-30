// Change only workgroup traversal. Never split a K reduction.
#include "allgemm.hip"
extern "C" int mapped(Catalog* cat, int j, int map, void*w,void*x,void*y,void*buf,hipStream_t stream) {
  if(!cat || cat->kind!=1 || j<0 || j>=int(cat->solutions.size()) || map<0 || map>32767) return -1;
  auto& p=cat->p;
  try {
    hipblaslt_ext::Gemm g(p.h,p.d,&cat->alpha,w,p.a,x,p.b,&cat->beta,y,p.c,y,p.c);
    hipblaslt_ext::GemmTuning t;
    t.setWgm((int16_t)map);
    auto algo=cat->solutions[j];
    size_t ws=0;
    auto rc=g.isAlgoSupported(algo,t,ws);
    if(rc || ws>Plan::scratch) return -100-int(rc);
    rc=g.initialize(algo,t,buf,false,stream);
    if(rc) return -200-int(rc);
    return g.run(stream);
  } catch (...) {return -900;}
}
