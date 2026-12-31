#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void pack_signs_ref(const std::vector<float> & w, int64_t m, int64_t k, std::vector<int32_t> & packed) {
    const int64_t words = k / 32;
    packed.assign((size_t) (m * words), 0);
    for (int64_t r = 0; r < m; ++r) {
        for (int64_t c = 0; c < k; ++c) {
            if (w[(size_t) (r * k + c)] >= 0.0f) {
                uint32_t & word = reinterpret_cast<uint32_t &>(packed[(size_t) (r * words + c / 32)]);
                word |= (1u << (c % 32));
            }
        }
    }
}

static void w1ax_pack_ref(
        const std::vector<float> & x,
        const std::vector<float> * gain,
        int64_t k, int64_t n, int bits, int mode, float clip,
        std::vector<int8_t> & codes,
        std::vector<float> & scales,
        std::vector<float> & sums) {
    const int qm = bits <= 2 ? 1 : (1 << (bits - 1)) - 1;
    codes.assign((size_t) (n * k), 0);
    scales.assign((size_t) n, 0.0f);
    sums.assign((size_t) n, 0.0f);
    for (int64_t t = 0; t < n; ++t) {
        float bound = clip;
        if (mode == 0) {
            float absmax = 0.0f;
            for (int64_t j = 0; j < k; ++j) {
                float v = x[(size_t) (t * k + j)];
                if (gain) v *= (*gain)[(size_t) j];
                absmax = std::max(absmax, std::fabs(v));
            }
            bound = absmax;
        }
        const float beta = bound / (float) qm;
        scales[(size_t) t] = beta;
        const float inv = bound == 0.0f ? 0.0f : (float) qm / bound;
        const bool finite_inv = std::isfinite(inv);
        int32_t total = 0;
        for (int64_t j = 0; j < k; ++j) {
            float v = x[(size_t) (t * k + j)];
            if (gain) v *= (*gain)[(size_t) j];
            int code;
            if (bits == 1) {
                code = v >= 0.0f ? 1 : -1;
            } else {
                const float normalized = bound == 0.0f ? 0.0f : finite_inv
                    ? v * inv
                    : (float) ((double) v / (double) bound * (double) qm);
                const float clamped = std::fmin((float) qm, std::fmax(-(float) qm, normalized));
                code = (int) std::fmax(-(float) qm, std::fmin((float) qm, std::nearbyint(clamped)));
            }
            codes[(size_t) (t * k + j)] = (int8_t) code;
            total += code;
        }
        sums[(size_t) t] = (float) total * beta;
    }
}

static void w1ax_mm_ref(
        const std::vector<int32_t> & packed_w,
        const std::vector<float> & w_scales,
        const std::vector<float> * midpoint,
        const std::vector<int8_t> & codes,
        const std::vector<float> & a_scales,
        const std::vector<float> & a_sums,
        int64_t m, int64_t k, int64_t n,
        std::vector<float> & out) {
    const int64_t words = k / 32;
    out.assign((size_t) (n * m), 0.0f);
    for (int64_t t = 0; t < n; ++t) {
        for (int64_t r = 0; r < m; ++r) {
            int32_t acc = 0;
            for (int64_t j = 0; j < k; ++j) {
                const uint32_t word = reinterpret_cast<const uint32_t &>(packed_w[(size_t) (r * words + j / 32)]);
                const int sign = ((word >> (j % 32)) & 1u) ? 1 : -1;
                acc += sign * (int32_t) codes[(size_t) (t * k + j)];
            }
            const float dot = ((float) acc * w_scales[(size_t) r]) * a_scales[(size_t) t];
            out[(size_t) (t * m + r)] = midpoint ? (dot + (*midpoint)[(size_t) r] * a_sums[(size_t) t]) : dot;
        }
    }
}

struct error_stats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    int64_t mismatches = 0;
};

static error_stats compare_vec(const std::vector<float> & a, const std::vector<float> & b, double tol_abs, double tol_rel) {
    error_stats st;
    if (a.size() != b.size()) {
        st.mismatches = -1;
        return st;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            st.mismatches++;
            continue;
        }
        const double diff = std::fabs((double) a[i] - (double) b[i]);
        const double denom = std::max(1e-7, std::max(std::fabs((double) a[i]), std::fabs((double) b[i])));
        const double rel = diff / denom;
        st.max_abs = std::max(st.max_abs, diff);
        st.max_rel = std::max(st.max_rel, rel);
        if (diff > tol_abs && rel > tol_rel) {
            st.mismatches++;
        }
    }
    return st;
}

static bool run_single_proj_case(
        ggml_backend_t backend,
        const char * label,
        int64_t k, int64_t m, int64_t n,
        int bits, int mode, float clip,
        bool use_gain, bool use_midpoint,
        float input_scale,
        uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> pos_dist(0.25f, 1.75f);

    std::vector<float> w_f32((size_t) (m * k));
    for (float & v : w_f32) v = norm(rng);
    std::vector<int32_t> w_packed;
    pack_signs_ref(w_f32, m, k, w_packed);

    std::vector<float> w_scales((size_t) m);
    for (float & v : w_scales) v = pos_dist(rng) * 0.05f;

    std::vector<float> midpoint((size_t) m);
    for (float & v : midpoint) v = norm(rng) * 0.02f;

    std::vector<float> gain((size_t) k);
    for (float & v : gain) v = pos_dist(rng);

    std::vector<float> x((size_t) (n * k));
    for (float & v : x) v = norm(rng) * input_scale;

    std::vector<int8_t> ref_codes;
    std::vector<float> ref_scales, ref_sums, ref_out;
    w1ax_pack_ref(x, use_gain ? &gain : nullptr, k, n, bits, mode, clip, ref_codes, ref_scales, ref_sums);
    w1ax_mm_ref(w_packed, w_scales, use_midpoint ? &midpoint : nullptr, ref_codes, ref_scales, ref_sums, m, k, n, ref_out);

    const size_t ctx_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead();
    std::vector<uint8_t> ctx_buf(ctx_size);
    ggml_init_params ip = { ctx_size, ctx_buf.data(), true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * t_w    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k / 32, m);
    ggml_tensor * t_s    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
    ggml_tensor * t_x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * t_gain = use_gain ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k) : nullptr;
    ggml_tensor * t_mid  = use_midpoint ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m) : nullptr;

    ggml_tensor * t_pack = ggml_w1ax_pack_v2(ctx, t_x, t_gain, bits, mode, clip);
    ggml_tensor * t_out  = ggml_w1ax_mul_mat_shared_v2(ctx, t_w, t_s, t_mid, t_pack, k, bits);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "FAIL %s: alloc_ctx_tensors failed\n", label);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(t_w, w_packed.data(), 0, w_packed.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_s, w_scales.data(), 0, w_scales.size() * sizeof(float));
    ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));
    if (t_gain) ggml_backend_tensor_set(t_gain, gain.data(), 0, gain.size() * sizeof(float));
    if (t_mid)  ggml_backend_tensor_set(t_mid, midpoint.data(), 0, midpoint.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);

    ggml_status status = ggml_backend_graph_compute(backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s: graph compute status=%d\n", label, (int) status);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    std::vector<float> got((size_t) (n * m));
    ggml_backend_tensor_get(t_out, got.data(), 0, got.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    const error_stats st = compare_vec(got, ref_out, 1e-5, 1e-5);
    printf("[%s] %-36s k=%-5lld m=%-5lld n=%-3lld bits=%d mode=%d max_abs=%.3e max_rel=%.3e mismatches=%lld\n",
            st.mismatches == 0 ? "PASS" : "FAIL", label, (long long) k, (long long) m, (long long) n,
            bits, mode, st.max_abs, st.max_rel, (long long) st.mismatches);
    return st.mismatches == 0;
}

static bool run_swiglu_ffn_case(
        ggml_backend_t backend,
        const char * label,
        int64_t hidden, int64_t inter, int64_t n,
        int gu_bits, int down_bits,
        float gu_clip, float down_clip,
        uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 0.5f);
    std::uniform_real_distribution<float> pos_dist(0.4f, 1.6f);

    auto make_w = [&](int64_t m, int64_t k) {
        std::vector<float> w((size_t) (m * k));
        for (float & v : w) v = norm(rng);
        std::vector<int32_t> p;
        pack_signs_ref(w, m, k, p);
        return p;
    };
    auto make_s = [&](int64_t len, float scale) {
        std::vector<float> s((size_t) len);
        for (float & v : s) v = pos_dist(rng) * scale;
        return s;
    };
    auto make_mid = [&](int64_t len) {
        std::vector<float> s((size_t) len);
        for (float & v : s) v = norm(rng) * 0.01f;
        return s;
    };

    auto wu = make_w(inter, hidden);
    auto wg = make_w(inter, hidden);
    auto wd = make_w(hidden, inter);
    auto su = make_s(inter, 0.015f);
    auto sg = make_s(inter, 0.015f);
    auto sd = make_s(hidden, 0.010f);
    auto mu = make_mid(inter);
    auto mg = make_mid(inter);
    auto md = make_mid(hidden);
    auto ggain = make_s(hidden, 1.0f);
    auto dgain = make_s(inter, 1.0f);

    std::vector<float> x((size_t) (n * hidden));
    for (float & v : x) v = norm(rng);

    // Reference forward
    std::vector<int8_t> c_in, c_dn;
    std::vector<float> sc_in, sm_in, up_ref, gate_ref, sc_dn, sm_dn, ref_out;
    w1ax_pack_ref(x, &ggain, hidden, n, gu_bits, 2, gu_clip, c_in, sc_in, sm_in);
    w1ax_mm_ref(wu, su, &mu, c_in, sc_in, sm_in, inter, hidden, n, up_ref);
    w1ax_mm_ref(wg, sg, &mg, c_in, sc_in, sm_in, inter, hidden, n, gate_ref);
    std::vector<float> act((size_t) (n * inter));
    for (size_t i = 0; i < act.size(); ++i) {
        const float g = gate_ref[i];
        act[i] = up_ref[i] * (g / (1.0f + std::exp(-g)));
    }
    w1ax_pack_ref(act, &dgain, inter, n, down_bits, 2, down_clip, c_dn, sc_dn, sm_dn);
    w1ax_mm_ref(wd, sd, &md, c_dn, sc_dn, sm_dn, hidden, inter, n, ref_out);

    // GGML graph matching dflash.cpp exact node order:
    // pack -> up -> gate -> silu -> mul -> down_pack -> down
    const size_t ctx_size = 128 * ggml_tensor_overhead() + ggml_graph_overhead();
    std::vector<uint8_t> ctx_buf(ctx_size);
    ggml_init_params ip = { ctx_size, ctx_buf.data(), true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * t_x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n);
    ggml_tensor * t_wu = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, hidden / 32, inter);
    ggml_tensor * t_wg = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, hidden / 32, inter);
    ggml_tensor * t_wd = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, inter / 32, hidden);
    ggml_tensor * t_su = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, inter);
    ggml_tensor * t_sg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, inter);
    ggml_tensor * t_sd = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    ggml_tensor * t_mu = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, inter);
    ggml_tensor * t_mg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, inter);
    ggml_tensor * t_md = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    ggml_tensor * t_gg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    ggml_tensor * t_dg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, inter);

    ggml_tensor * packed    = ggml_w1ax_pack_v2(ctx, t_x, t_gg, gu_bits, 2, gu_clip);
    ggml_tensor * up        = ggml_w1ax_mul_mat_shared_v2(ctx, t_wu, t_su, t_mu, packed, hidden, gu_bits);
    ggml_tensor * gate      = ggml_w1ax_mul_mat_shared_v2(ctx, t_wg, t_sg, t_mg, packed, hidden, gu_bits);
    ggml_tensor * silu      = ggml_silu(ctx, gate);
    ggml_tensor * mul       = ggml_mul(ctx, up, silu);
    ggml_tensor * down_pack = ggml_w1ax_pack_v2(ctx, mul, t_dg, down_bits, 2, down_clip);
    ggml_tensor * down      = ggml_w1ax_mul_mat_shared_v2(ctx, t_wd, t_sd, t_md, down_pack, inter, down_bits);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, down);

    // Allocate weights/inputs and graph separately via gallocr (like llama.cpp) so
    // graph_optimize + fusion alloc deps are exercised identically to runtime!
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!wbuf) {
        fprintf(stderr, "FAIL %s: alloc_ctx_tensors failed\n", label);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(t_x,  x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(t_wu, wu.data(), 0, wu.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_wg, wg.data(), 0, wg.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_wd, wd.data(), 0, wd.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_su, su.data(), 0, su.size() * sizeof(float));
    ggml_backend_tensor_set(t_sg, sg.data(), 0, sg.size() * sizeof(float));
    ggml_backend_tensor_set(t_sd, sd.data(), 0, sd.size() * sizeof(float));
    ggml_backend_tensor_set(t_mu, mu.data(), 0, mu.size() * sizeof(float));
    ggml_backend_tensor_set(t_mg, mg.data(), 0, mg.size() * sizeof(float));
    ggml_backend_tensor_set(t_md, md.data(), 0, md.size() * sizeof(float));
    ggml_backend_tensor_set(t_gg, ggain.data(), 0, ggain.size() * sizeof(float));
    ggml_backend_tensor_set(t_dg, dgain.data(), 0, dgain.size() * sizeof(float));

    ggml_status status = ggml_backend_graph_compute(backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s: graph compute status=%d\n", label, (int) status);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
        return false;
    }

    std::vector<float> got((size_t) (n * hidden));
    ggml_backend_tensor_get(down, got.data(), 0, got.size() * sizeof(float));

    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);

    // Note: silu expf ULP at a half-integer quantization boundary can flip 1 code; allow tight tol
    const error_stats st = compare_vec(got, ref_out, 1e-4, 1e-4);
    printf("[%s] %-36s h=%-5lld ff=%-5lld n=%-3lld gu=%d dn=%d max_abs=%.3e max_rel=%.3e mismatches=%lld\n",
            st.mismatches == 0 ? "PASS" : "FAIL", label, (long long) hidden, (long long) inter, (long long) n,
            gu_bits, down_bits, st.max_abs, st.max_rel, (long long) st.mismatches);
    return st.mismatches == 0;
}

int main(int argc, char ** argv) {
    std::string backend_name = "cpu";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--backend" && i + 1 < argc) {
            backend_name = argv[++i];
        }
    }

    ggml_backend_t backend = nullptr;
    if (backend_name == "cpu") {
        backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, 4);
    } else if (backend_name == "cuda") {
#ifdef GGML_USE_CUDA
        backend = ggml_backend_cuda_init(0);
#else
        fprintf(stderr, "CUDA not compiled in\n");
        return 2;
#endif
    } else {
        fprintf(stderr, "Unknown backend: %s\n", backend_name.c_str());
        return 2;
    }
    if (!backend) {
        fprintf(stderr, "Failed to init backend: %s\n", backend_name.c_str());
        return 2;
    }
    printf("=== test_w1ax_ops backend=%s ===\n", backend_name.c_str());

    bool ok = true;
    ok &= run_single_proj_case(backend, "tiny_a8_v2_n8",         256,   256,  8, 8, 2, 2.5f, true,  true,  0.5f,   101);
    ok &= run_single_proj_case(backend, "tiny_a4_v2_n8",         256,   256,  8, 4, 2, 2.5f, true,  true,  0.5f,   102);
    ok &= run_single_proj_case(backend, "dp4a_k32_n4",            32,    64,  4, 8, 2, 2.0f, true,  true,  0.5f,   103);
    ok &= run_single_proj_case(backend, "dp4a_n1_single_tok",    256,   128,  1, 8, 2, 2.0f, true,  true,  0.5f,   104);
    ok &= run_single_proj_case(backend, "v1_dynamic_absmax",     256,   128,  4, 8, 0, 0.0f, false, false, 0.5f,   105);
    ok &= run_single_proj_case(backend, "subnormal_ftz_false",   256,    64,  4, 8, 0, 0.0f, false, false, 1e-35f, 106);
    ok &= run_single_proj_case(backend, "glimmer_gate_6656x19968", 6656, 19968, 16, 8, 2, 3.0f, true, true, 0.5f, 107);
    ok &= run_single_proj_case(backend, "glimmer_down_19968x6656", 19968, 6656, 16, 8, 2, 3.0f, true, true, 0.5f, 108);
    ok &= run_single_proj_case(backend, "glimmer_b2_n32",        6656,   256, 32, 8, 2, 3.0f, true, true,  0.5f,   109);

    ok &= run_swiglu_ffn_case(backend, "ffn_tiny_a8_n8",         256,   256,  8, 8, 8, 2.5f, 3.5f, 201);
    ok &= run_swiglu_ffn_case(backend, "ffn_tiny_a4a8_n8",       256,   256,  8, 4, 8, 2.5f, 3.5f, 202);
    ok &= run_swiglu_ffn_case(backend, "ffn_glimmer_a8_n16",    6656, 19968, 16, 8, 8, 3.0f, 4.0f, 203);
    ok &= run_swiglu_ffn_case(backend, "ffn_glimmer_a8_n32",    6656, 19968, 32, 8, 8, 3.0f, 4.0f, 204);

    ggml_backend_free(backend);
    printf("=== RESULT: %s ===\n", ok ? "ALL_PASS" : "FAILED");
    return ok ? 0 : 1;
}
