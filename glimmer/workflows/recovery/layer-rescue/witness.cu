#include "w1a1.cuh"
#include "mmvq.cuh"
#include "top-k.cuh"
#include "ggml-impl.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>

static constexpr int V=202048;
static float * raw=nullptr;
static const void * registered[15];
static int nq=0;
extern "C" void rescue_q(const ggml_tensor * w);
extern "C" void rescue_rank(const int32_t *,const float *);
extern "C" void rescue_q(const ggml_tensor * w) {
    GGML_ASSERT(w && w->type==GGML_TYPE_Q4_K);
    if(!w->data) return;
    for(int i=0;i<nq;i++) if(registered[i]==w->data) return;
    GGML_ASSERT(nq<15);
    registered[nq++]=w->data;
}
static bool target(const ggml_tensor * w, const ggml_tensor * dst) {
    if(ggml_nrows(dst)!=4 || w->ne[0]*w->ne[1]!=6656*19968) return false;
    for(int i=0;i<nq;i++) if(registered[i]==w->data) return true;
    return false;
}

void ggml_cuda_w1a1_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static auto orig=(decltype(&ggml_cuda_w1a1_mul_mat))dlsym(RTLD_NEXT,"_Z22ggml_cuda_w1a1_mul_matR25ggml_backend_cuda_contextP11ggml_tensor");
    GGML_ASSERT(orig);
    orig(ctx,dst);
    if(dst->ne[1]==4){
        auto w=dst->src[0],pack=dst->src[3];
        GGML_ASSERT(w->type==GGML_TYPE_I32 && ggml_get_op_params_i32(pack,0)==8 && dst->src[4]);
        fprintf(stderr,"RESCUE W1A8 %s\n",w->name);
    }
}
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    static auto orig=(decltype(&ggml_cuda_mul_mat_vec_q))dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host");
    GGML_ASSERT(orig);
    orig(ctx,w,x,ids,dst,fusion);
    if(target(w,dst)){
        GGML_ASSERT(w->type==GGML_TYPE_Q4_K);
        fprintf(stderr,"RESCUE Q4_K %s\n",w->name);
    }
}
void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static auto orig=(decltype(&ggml_cuda_op_top_k))dlsym(RTLD_NEXT,"_Z18ggml_cuda_op_top_kR25ggml_backend_cuda_contextP11ggml_tensor");
    GGML_ASSERT(orig);
    auto x=dst->src[0];
    if(getenv("FM_DENSE") && x->ne[0]==V && ggml_nrows(x)==4 && dst->ne[0]==16){
        GGML_ASSERT(x->type==GGML_TYPE_F32 && ggml_is_contiguous(x));
        if(!raw) CUDA_CHECK(cudaMallocHost(&raw,V*sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(raw,(const float *)x->data+V,V*sizeof(float),cudaMemcpyDeviceToHost,ctx.stream()));
    }
    orig(ctx,dst);
}

extern "C" void rescue_rank(const int32_t * data,const float * unary){
    static FILE * src=fopen(getenv("RESCUE_IDS"),"rb");
    static FILE * out=fopen(getenv("RESCUE_RANK"),"wbx");
    int ids[35];
    GGML_ASSERT(raw && src && out && fread(ids,sizeof(ids),1,src)==1);
    GGML_ASSERT(data[0]==ids[0] && data[1]==ids[1]);
    float floor=INFINITY;
    for(int j=0;j<16;j++){
        GGML_ASSERT(raw[data[6+j]]==unary[j]);
        floor=std::min(floor,unary[j]);
    }
    int g=ids[2],rank=1,ties=0,higher=0;
    float other=-INFINITY;
    for(int i=0;i<V;i++){
        GGML_ASSERT(std::isfinite(raw[i]));
        higher+=raw[i]>floor;
        if(i==g) continue;
        rank+=raw[i]>raw[g];
        ties+=raw[i]==raw[g];
        other=std::max(other,raw[i]);
    }
    GGML_ASSERT(higher<=15);
    fprintf(out,"%d %d %d %.9g %.9g",g,rank,ties,raw[g],other);
    for(int i=3;i<35;i++) fprintf(out," %.9g",raw[ids[i]]);
    fprintf(out,"\n");
    fflush(out);
}
