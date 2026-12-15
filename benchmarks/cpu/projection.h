#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

static int32_t bitdraft_dot(const uint8_t * w, const int8_t * q, int64_t k, bool scalar) {
    if (!scalar) {
#if defined(__AVX2__)
        const __m256i lanes = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                               0x0101010101010101LL, 0);
        const __m256i bits = _mm256_set1_epi64x(0x8040201008040201ULL);
        __m256i acc = _mm256_setzero_si256();
        for (int64_t i = 0; i < k; i += 32) {
            int32_t word;
            memcpy(&word, w + i/8, 4);
            __m256i x = _mm256_shuffle_epi8(_mm256_set1_epi32(word), lanes);
            __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(x, bits), _mm256_setzero_si256());
            __m256i v = _mm256_loadu_si256((const __m256i *)(q+i));
            __m256i signed_v = _mm256_sub_epi8(_mm256_xor_si256(v, neg), neg);
            __m256i pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), signed_v);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
        }
        __m128i a = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        a = _mm_hadd_epi32(a, a);
        return _mm_cvtsi128_si32(_mm_hadd_epi32(a, a));
#elif defined(__ARM_FEATURE_DOTPROD)
        const uint8x16_t bits = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
        const uint8x16_t index = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
        int32x4_t acc = vdupq_n_s32(0);
        for (int64_t i = 0; i < k; i += 16) {
            uint16_t word;
            memcpy(&word, w + i/8, 2);
            uint8x16_t x = vqtbl1q_u8(vreinterpretq_u8_u16(vdupq_n_u16(word)), index);
            int8x16_t signs = vbslq_s8(vtstq_u8(x, bits), vdupq_n_s8(1), vdupq_n_s8(-1));
            acc = vdotq_s32(acc, signs, vld1q_s8(q+i));
        }
        return vaddvq_s32(acc);
#endif
    }
    int32_t sum = 0;
    for (int64_t i = 0; i < k; ++i) {
        sum += (w[i/8] >> (i%8)) & 1 ? q[i] : -q[i];
    }
    return sum;
}

static void ggml_compute_forward_w1ax_pack(
        const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_w1ax_is_supported(dst) && ggml_get_op_params_i32(dst, 1) == 2);
    const int bits = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(fegetround() == FE_TONEAREST);
    GGML_ASSERT(bits == 4 || bits == 8);
    const float limit = (float)((1 << (bits-1))-1);
    const float clip = ggml_get_op_params_f32(dst, 2);
    const float inv = limit/clip, beta = clip/limit;
    GGML_ASSERT(isfinite(inv) && inv > 0);
    const int64_t k = dst->src[0]->ne[0], n = dst->src[0]->ne[1];
    const float * x = dst->src[0]->data;
    const float * gain = dst->src[1] ? dst->src[1]->data : NULL;
    int8_t * q = dst->data;
    float * scales = (float *)(q+k*n);
    for (int64_t t = params->ith; t < n; t += params->nth) {
        int sum = 0;
        for (int64_t j = 0; j < k; ++j) {
            const float v = x[t*k+j]*(gain ? gain[j] : 1.0f);
            q[t*k+j] = (int8_t) nearbyintf(fminf(limit, fmaxf(-limit, v*inv)));
            sum += q[t*k+j];
        }
        scales[t] = beta;
        scales[t+n] = (float)sum*beta;
    }
}

static void ggml_compute_forward_w1a1_mul_mat(
        const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_w1ax_is_supported(dst));
    const int64_t k = dst->src[2]->ne[0], n = dst->ne[1], m = dst->ne[0];
    const uint8_t * w = dst->src[0]->data;
    const float * scale = dst->src[1]->data;
    const int8_t * q = dst->src[3]->data;
    const float * beta = (const float *)(q+k*n);
    const float * mid = dst->src[4] ? dst->src[4]->data : NULL;
    float * out = dst->data;
    const bool scalar = getenv("BITDRAFT_CPU_SCALAR") != NULL;
    if (params->ith == 0 && getenv("BITDRAFT_CPU_TRACE")) {
#if defined(__ARM_FEATURE_DOTPROD)
        const char * path = "neon";
#elif defined(__AVX2__)
        const char * path = "avx2";
#else
        const char * path = "scalar";
#endif
        fprintf(stderr, "bitdraft-cpu %s k=%lld n=%lld\n", scalar ? "scalar" : path, (long long)k, (long long)n);
    }
    for (int64_t r = m*params->ith/params->nth; r < m*(params->ith+1)/params->nth; ++r) {
        for (int64_t t = 0; t < n; ++t) {
            const int sum = bitdraft_dot(w+r*(k/8), q+t*k, k, scalar);
            volatile float scaled = ((float)sum*scale[r])*beta[t];
            volatile float offset = mid ? mid[r]*beta[n+t] : 0.0f;
            out[t*m+r] = scaled + offset;
        }
    }
}
