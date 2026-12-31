from pathlib import Path
p=Path('src/ggml/src/ggml-cuda/mm.cu')
s=(Path('../../../qwen4/runtime-dc')/p).read_text().replace('#include "mmvq.cuh"', '#include "mmvq-config.cuh"')
i=s.index('            columns.ne[2] = outputs.ne[2] = ne11;')
j=s.index('            auto & dc',i)
s=s[:i]+'''            const int tile = use_q ? dc_mmvq_tile(src0, ne11, cc) : 1;
            columns.ne[2] = outputs.ne[2] = ne11 / tile;
            columns.ne[1] = outputs.ne[1] = tile;
            columns.nb[2] = columns.nb[1] * tile;
            outputs.nb[2] = outputs.nb[1] * tile;
            if (use_q && ne11 > 1 && ne11 <= 32) {
                static std::atomic<bool> seen[33][5] {};
                if (!seen[ne11][tile].load(std::memory_order_relaxed) &&
                        !seen[ne11][tile].exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "dc_tile width=%lld tile=%d type=%s\\n", (long long) ne11, tile, ggml_type_name(src0->type));
                }
            }
'''+s[j:]
i=s.index('static __global__ void k_compute_batched_ptrs')
s=s[:i]+'''static int dc_mmvq_tile(const ggml_tensor * x, int64_t width, int cc) {
    static const int cap = [] {
        const char * v = std::getenv("GGML_CUDA_DC_TILE");
        return v ? std::atoi(v) : 1;
    }();
    if (cap <= 1 || width <= 1 || cc != GGML_CUDA_CC_BLACKWELL ||
            ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_BLACKWELL) {
        return 1;
    }
    const auto one = ggml_cuda_mmvq_get_config_blackwell(x->type, 1, GGML_CUDA_MMVQ_K_DEFAULT);
    const auto small = ggml_cuda_mmvq_get_config_blackwell(x->type, 1, GGML_CUDA_MMVQ_K_SMALL);
    const auto large = ggml_cuda_mmvq_get_config_blackwell(x->type, 1, GGML_CUDA_MMVQ_K_LARGE);
    if (one.type == GGML_TYPE_COUNT || large.type != GGML_TYPE_COUNT ||
            (small.type != GGML_TYPE_COUNT && (small.nthreads != one.nthreads || small.vdr != one.vdr))) {
        return 1;
    }
    for (int t = std::min(cap, 4); t > 1; --t) {
        const auto wide = ggml_cuda_mmvq_get_config_blackwell(x->type, t, GGML_CUDA_MMVQ_K_DEFAULT);
        if (width % t == 0 && wide.type == one.type && x->ne[1] % wide.I == 0 &&
                wide.nthreads == one.nthreads && wide.vdr == one.vdr) {
            return t;
        }
    }
    return 1;
}

'''+s[i:]
p.write_text(s)
