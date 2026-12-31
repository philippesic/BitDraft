#include "w1a1.cuh"
#include "ggml-impl.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

template<int mode>
static __global__ void evaluate(const uint32_t *w, const float *scale, const float *mid, const float *x,
        const int8_t *codes, const float *beta, float clip, int k, int m, float *y) {
    int row = 4 * blockIdx.x + threadIdx.y;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    float dot = 0, sum = 0;
    for (int j = lane; j < k; j += 32) {
        uint32_t bits = w[row*(k/32)+j/32];
        float a = mode == 0 ? float(codes[t*k+j]) : x[t*k+j];
        if (mode == 1) a = fmaxf(-clip, fminf(clip, a));
        dot = __fadd_rn(dot, (bits & (1u<<lane)) ? a : -a);
        sum = __fadd_rn(sum, a);
    }
    for (int i=16; i>0; i/=2) {
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, i));
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, i));
    }
    if (!lane) {
        float b = mode == 0 ? beta[t] : 1.f;
        float z = __fmul_rn(__fmul_rn(dot,scale[row]),b);
        y[t*m+row] = __fadd_rn(z,__fmul_rn(mid[row],__fmul_rn(sum,b)));
    }
}

void ggml_cuda_w1a1_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * act=dst->src[2], *pack=dst->src[3];
    int k=act->ne[0], n=act->ne[1], m=dst->ne[0];
    GGML_ASSERT(n>=1 && n<=4 && m*k==6656*19968 && (k==6656 || k==19968) && pack->src[0]==act);
    GGML_ASSERT(ggml_get_op_params_i32(pack,0)==8 && ggml_get_op_params_i32(pack,1)!=0);
    GGML_ASSERT(act->type==GGML_TYPE_F32 && ggml_is_contiguous(act) && dst->src[4]);
    const auto layout=ggml_w1ax_pack_layout(k,n,8);
    const float clip=ggml_get_op_params_f32(pack,2);
    static const char *mode = std::getenv("FM_ACT");
    static int count=0;
    if (n!=4 || ++count<=15) fprintf(stderr,"FM_DOT mode=%s w=%s k=%d m=%d n=%d clip=%g\n",mode,dst->src[0]->name,k,m,n,clip);
    #define EXEC(i) evaluate<i><<<dim3(m/4,n),dim3(32,4),0,ctx.stream()>>>((const uint32_t*)dst->src[0]->data,(const float*)dst->src[1]->data,(const float*)dst->src[4]->data,(const float*)act->data,(const int8_t*)pack->data,(const float*)pack->data+layout.scale_offset,clip,k,m,(float*)dst->data)
    if (!strcmp(mode,"codes")) { EXEC(0); }
    else if (!strcmp(mode,"clip")) { EXEC(1); }
    else if (!strcmp(mode,"float")) { EXEC(2); }
    else { GGML_ABORT("bad ablation"); }
    GGML_ASSERT(cudaGetLastError()==cudaSuccess);
}
