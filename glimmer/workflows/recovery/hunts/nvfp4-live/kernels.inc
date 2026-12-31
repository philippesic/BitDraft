struct ggml_backend_cuda_context;
struct ggml_cuda_mm_fusion_args_host;
struct Count { long calls, scalar, fusion, gpu; };
static Count counts[3][513][33];

static void observe(int path, const ggml_tensor *x, const ggml_tensor *y, ggml_tensor *out, const ggml_cuda_mm_fusion_args_host *args) {
    if (x->type != GGML_TYPE_NVFP4) return;
    if (y->ne[1] > 512 || y->ne[2] > 32 || out->op != GGML_OP_MUL_MAT) std::abort();
    if (!strcmp(x->name,"output.weight")) std::fprintf(stderr,"live_cuda_head width=%ld w=%p scale=%p\n", long(y->ne[1]), x->data, out->src[2] ? out->src[2]->data : nullptr);
    auto &c = counts[path][y->ne[1]][y->ne[2]];
    ++c.calls;
    c.scalar += out->src[2] && ggml_nelements(out->src[2]) == 1;
    c.fusion += args != nullptr;
    c.gpu += ggml_backend_buffer_is_host(x->buffer) == false;
}

#define OBSERVE(NAME, PATH, MANGLED) \
void NAME(ggml_backend_cuda_context &ctx, const ggml_tensor *x, const ggml_tensor *y, const ggml_tensor *ids, ggml_tensor *out, const ggml_cuda_mm_fusion_args_host *args) { \
    static auto orig = reinterpret_cast<decltype(&NAME)>(dlsym(RTLD_NEXT, MANGLED "R25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host")); \
    if (!orig) std::abort(); \
    observe(PATH,x,y,out,args); \
    orig(ctx,x,y,ids,out,args); \
}
OBSERVE(ggml_cuda_mul_mat_vec_q,0,"_Z23ggml_cuda_mul_mat_vec_q")
OBSERVE(ggml_cuda_mul_mat_q_few,1,"_Z23ggml_cuda_mul_mat_q_few")
OBSERVE(ggml_cuda_mul_mat_q,2,"_Z19ggml_cuda_mul_mat_q")

__attribute__((destructor)) static void report() {
    const char *names[] = {"mmvq","mmq_few","mmq"};
    for(int p=0;p<3;++p) for(int w=1;w<=512;++w) for(int g=1;g<=32;++g) {
        auto c = counts[p][w][g];
        if (c.calls) std::fprintf(stderr,"NVFP4 path=%s cols=%d groups=%d calls=%ld scalar=%ld args=%ld device=%ld\n",names[p],w,g,c.calls,c.scalar,c.fusion,c.gpu);
    }
}
