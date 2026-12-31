#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstring>

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();

extern "C" int q4_linear(const void * data, const float * x, float * result, int rows, int cols, int count, const char * name) {
    ggml_cpu_init();
    ggml_context * weights = ggml_init({1 << 20, nullptr, true});
    ggml_tensor * w = ggml_new_tensor_2d(weights, GGML_TYPE_Q4_K, cols, rows);
    ggml_set_name(w, name);
    auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(weights, ggml_backend_cpu_repack_buffer_type());
    assert(buffer && w->extra && ggml_nbytes(w) == size_t(rows) * (cols / 256) * 144);
    ggml_backend_tensor_set(w, data, 0, ggml_nbytes(w));
    ggml_context * ctx = ggml_init({32 << 20, nullptr, false});
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, count);
    std::memcpy(a->data, x, ggml_nbytes(a));
    ggml_tensor * y = ggml_mul_mat(ctx, w, a);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    int status = ggml_graph_compute_with_ctx(ctx, graph, 4);
    assert(ggml_nbytes(y) == size_t(count) * rows * sizeof(float));
    if (status == GGML_STATUS_SUCCESS) {
        std::memcpy(result, y->data, ggml_nbytes(y));
    }
    ggml_free(ctx);
    ggml_backend_buffer_free(buffer);
    ggml_free(weights);
    return status;
}
