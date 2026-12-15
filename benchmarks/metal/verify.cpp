#include "ggml.h"
#ifdef BITDRAFT_VERIFY_CPU
#include "ggml-cpu.h"
#else
#include "ggml-metal.h"
#endif
#include "ggml-alloc.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    ggml_context *model = nullptr;
    auto file = gguf_init_from_file(argv[1], {false, &model});
#ifdef BITDRAFT_VERIFY_CPU
    auto backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 4);
#else
    auto backend = ggml_backend_metal_init();
#endif
    GGML_ASSERT(file && model && backend);
    std::mt19937 gen(287);
    std::normal_distribution<float> random;
    size_t outputs = 0, codes = 0;
    for (int n : {4, 1, 3, 5, 8}) {
        for (int i = 0; i < 18; ++i) {
            bool down = i % 3 == 2;
            std::string prefix = "blk." + std::to_string(i / 3) + ".ffn_";
            std::string base = prefix + (down ? "down" : i % 3 ? "up" : "gate");
            auto field = [&](std::string name) { return gguf_find_key(file, (base + name).c_str()); };
            int bits = down ? 8 : 4;
            GGML_ASSERT(gguf_get_val_u32(file, field(".w1ax.bits")) == uint32_t(bits));
            GGML_ASSERT(gguf_get_val_u32(file, field(".w1ax.mode")) == 2);
            const auto key = field(".w1ax.clip");
            float clip = gguf_get_kv_type(file, key) == GGUF_TYPE_UINT16
                             ? ggml_fp16_to_fp32(gguf_get_val_u16(file, key))
                             : gguf_get_val_f32(file, key);
            int limit = (1 << (bits - 1)) - 1;
            float inv = limit / clip, beta = clip / limit;
            auto ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
            auto source = [&](std::string name) {
                auto tensor = ggml_get_tensor(model, name.c_str());
                GGML_ASSERT(tensor);
                return tensor;
            };
            auto weights = source(base + ".w1a1_packed");
            auto scales = source(base + ".w1a1_scale");
            auto mid = source(base + ".w1ax_midpoint");
            auto gain = source(prefix + (down ? "down" : "gate") + ".w1ax_gain");
            GGML_ASSERT(scales->type == GGML_TYPE_F32 && mid->type == GGML_TYPE_F32 &&
                        gain->type == GGML_TYPE_F32);
            int k = weights->ne[0] * 32, m = weights->ne[1];
            auto w = ggml_dup_tensor(ctx, weights);
            auto s = ggml_dup_tensor(ctx, scales);
            auto g = ggml_dup_tensor(ctx, gain);
            auto z = ggml_dup_tensor(ctx, mid);
            auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            auto q = ggml_w1ax_pack(ctx, x, bits);
            GGML_ASSERT(!ggml_backend_supports_op(backend, q));
            q->op_params[1] = 2;
            memcpy(q->op_params + 2, &clip, 4);
            q->src[1] = g;
            auto y = ggml_w1ax_mul_mat_shared(ctx, w, s, q, k, bits);
            y->src[4] = z;
            GGML_ASSERT(ggml_backend_supports_op(backend, q));
            GGML_ASSERT(ggml_backend_supports_op(backend, y));
            auto graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            GGML_ASSERT(buf);
            for (auto pair : {std::make_pair(w, weights), std::make_pair(s, scales),
                              std::make_pair(g, gain), std::make_pair(z, mid)})
                ggml_backend_tensor_set(pair.first, pair.second->data, 0, ggml_nbytes(pair.first));
            std::vector<float> input(k * n), output(m * n), expected(m * n);
            std::vector<int8_t> packed(k * n + 8 * n), observed(packed.size());
            for (int t = 0; t < n; ++t) {
                int sum = 0;
                for (int j = 0; j < k; ++j) {
                    int h = t * k + j;
                    input[h] = random(gen) * clip * 0.6f;
                    if (n == 8 && t < 3)
                        input[h] = float(t - 1) * clip * 128;
                    if (j % 127 == 0)
                        input[h] = 0;
                    auto v = input[h] * static_cast<float *>(gain->data)[j];
                    packed[h] = int8_t(std::nearbyint(std::clamp(v * inv, -float(limit), float(limit))));
                    sum += packed[h];
                }
                float total = sum * beta;
                memcpy(packed.data() + k * n + 4 * t, &beta, 4);
                memcpy(packed.data() + k * n + 4 * (n + t), &total, 4);
                for (int r = 0; r < m; ++r) {
                    auto row = static_cast<uint32_t *>(weights->data) + r * (k / 32);
                    int dot = 0;
                    for (int j = 0; j < k; ++j)
                        dot += ((row[j / 32] >> (j % 32)) & 1) ? packed[t * k + j] : -packed[t * k + j];
                    expected[t * m + r] = (float(dot) * static_cast<float *>(scales->data)[r]) * beta +
                                          static_cast<float *>(mid->data)[r] * total;
                }
            }
            ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(q, observed.data(), 0, observed.size());
            ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
            if (packed != observed) {
                auto j =
                    std::mismatch(packed.begin(), packed.end(), observed.begin()).first - packed.begin();
                fprintf(stderr, "pack mismatch n=%d %s byte %td expected=%d got=%d\n", n, base.c_str(),
                        j, packed[j], observed[j]);
                return 3;
            }
            for (int j = 0; j < m * n; ++j)
                if (memcmp(&output[j], &expected[j], 4)) {
                    fprintf(stderr, "projection mismatch n=%d %s index %d expected=%a got=%a\n", n,
                            base.c_str(), j, expected[j], output[j]);
                    return 4;
                }
            codes += n * k;
            outputs += n * m;
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        printf("n=%d exact cumulative codes=%zu outputs=%zu\n", n, codes, outputs);
        fflush(stdout);
    }
    ggml_backend_free(backend);
    gguf_free(file);
    ggml_free(model);
}
