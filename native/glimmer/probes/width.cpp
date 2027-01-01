#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr int hidden = 6656;
constexpr int layers = 4;
constexpr int runs = 12;

struct Projection {
    ggml_tensor * signs;
    ggml_tensor * scales;
    ggml_tensor * mid;

    Projection(ggml_context * ctx, int k, int m)
        : signs(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k / 32, m)),
          scales(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m)),
          mid(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m)) {}

    ggml_tensor * apply(ggml_context * ctx, ggml_tensor * packed) const {
        return ggml_w1ax_mul_mat_shared_v2(ctx, signs, scales, mid, packed, signs->ne[0] * 32, 8);
    }
};

struct Layer {
    Projection up, gate, down;
    ggml_tensor * in_gain;
    ggml_tensor * out_gain;

    Layer(ggml_context * ctx, int width)
        : up(ctx, hidden, width), gate(ctx, hidden, width), down(ctx, width, hidden),
          in_gain(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden)),
          out_gain(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width)) {}

    ggml_tensor * apply(ggml_context * ctx, ggml_tensor * x) const {
        auto packed = ggml_w1ax_pack_v2(ctx, x, in_gain, 8, 2, 3.0f);
        auto u = up.apply(ctx, packed);
        auto g = gate.apply(ctx, packed);
        auto product = ggml_mul(ctx, u, ggml_silu(ctx, g));
        return down.apply(ctx, ggml_w1ax_pack_v2(ctx, product, out_gain, 8, 2, 4.0f));
    }
};

void fill(ggml_tensor * t, std::mt19937 & rng, float mean, float extent) {
    std::uniform_real_distribution<float> dist(mean - extent, mean + extent);
    std::vector<float> values(ggml_nelements(t));
    for (auto & x : values) x = dist(rng);
    ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
}

uint64_t digest(const std::vector<float> & data, size_t count) {
    const auto * bytes = reinterpret_cast<const uint8_t *>(data.data());
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < count * sizeof(float); ++i) hash = (hash ^ bytes[i]) * 1099511628211ULL;
    return hash;
}

uint64_t measure(ggml_backend_t backend, const std::vector<Layer> & stack, int seed, int width, int n) {
    ggml_context * ctx = ggml_init({128 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    auto input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n);
    auto output = input;
    for (auto & layer : stack) output = layer.apply(ctx, output);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) throw std::runtime_error("activation allocation");
    std::mt19937 rng(1000 + seed);
    fill(input, rng, 0, 1.7f);
    auto batch = [&]() {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < runs; ++i) {
            if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("graph execution");
            }
        }
        ggml_backend_synchronize(backend);
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count()
                / (runs * layers / 2);
    };
    batch();
    std::array<double, 7> times;
    for (auto & t : times) t = batch();
    std::sort(times.begin(), times.end());
    std::vector<float> y(ggml_nelements(output));
    ggml_backend_tensor_get(output, y.data(), 0, ggml_nbytes(output));
    if (!std::all_of(y.begin(), y.end(), [](float x) { return std::isfinite(x); }) ||
        std::all_of(y.begin(), y.end(), [](float x) { return x == 0; })) {
        throw std::runtime_error("invalid output");
    }
    auto first = digest(y, hidden);
    std::printf("seed=%d width=%d n=%d first=%016llx hash=%016llx pair_us=%.2f min=%.2f max=%.2f\n",
                seed, width, n, (unsigned long long) first, (unsigned long long) digest(y, y.size()),
                times[3], times.front(), times.back());
    std::fflush(stdout);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return first;
}

void screen(ggml_backend_t backend, int seed, int width) {
    ggml_context * ctx = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    std::vector<Layer> stack;
    for (int i = 0; i < layers; ++i) stack.emplace_back(ctx, width);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) throw std::runtime_error("weight allocation");
    std::mt19937 rng(seed);
    for (auto & layer : stack) {
        for (auto p : {layer.up, layer.gate, layer.down}) {
            std::vector<uint32_t> words(ggml_nelements(p.signs));
            for (auto & x : words) x = rng();
            ggml_backend_tensor_set(p.signs, words.data(), 0, ggml_nbytes(p.signs));
            float scale = 1.2f / std::sqrt(float(p.signs->ne[0] * 32));
            fill(p.scales, rng, scale, scale * 0.2f);
            fill(p.mid, rng, 0, scale * 0.1f);
        }
        fill(layer.in_gain, rng, 1, 0.1f);
        fill(layer.out_gain, rng, 1, 0.1f);
    }
    auto first = measure(backend, stack, seed, width, 1);
    for (int n : {3, 4, 8, 12, 16}) {
        if (measure(backend, stack, seed, width, n) != first) {
            throw std::runtime_error("first-column mismatch");
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

}

int main(int argc, char ** argv) {
    bool pilot = argc == 2 && std::strcmp(argv[1], "--pilot") == 0;
    if (argc != 1 && !pilot) return 2;
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) return 1;
    std::array<int, 8> widths = {8192, 12288, 16384, 19968, 32768, 49152, 65536, 98304};
    for (int seed : {203, 204}) {
        for (int width : widths) {
            if (!pilot || width == 19968) screen(backend, seed, width);
        }
        std::reverse(widths.begin(), widths.end());
    }
    ggml_backend_free(backend);
}
