from pathlib import Path
p=Path('src/ggml/src/ggml-cuda/mm.cu')
s=(Path('../../../qwen4/runtime-dc')/p).read_text()
i=s.index('            columns.ne[2] = outputs.ne[2] = ne11;')
j=s.index('            auto & dc',i)
s=s[:i]+'''            static const int cap = [] {
                const char * v = std::getenv("GGML_CUDA_DC_TILE");
                return v ? std::atoi(v) : 1;
            }();
            int tile = 1;
            if (use_q && cap > 1 && cc == GGML_CUDA_CC_BLACKWELL &&
                    ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_BLACKWELL &&
                    src0->type != GGML_TYPE_IQ4_XS && ne01 % 2 == 0) {
                for (int t = std::min(cap, 4); t > 1; --t) {
                    if (ne11 % t == 0 && ggml_cuda_should_use_mmvq(src0->type, cc, t)) {
                        tile = t;
                        break;
                    }
                }
            }
            columns.ne[2] = outputs.ne[2] = ne11 / tile;
            columns.ne[1] = outputs.ne[1] = tile;
            columns.nb[2] = columns.nb[1] * tile;
            outputs.nb[2] = outputs.nb[1] * tile;
            if (use_q && ne11 > 1) {
                static std::atomic<bool> seen[33][5] {};
                if (ne11 <= 32 && !seen[ne11][tile].exchange(true)) {
                    std::fprintf(stderr, "dc_tile width=%lld tile=%d type=%s\\n", (long long) ne11, tile, ggml_type_name(src0->type));
                }
            }
'''+s[j:]
p.write_text(s)
