#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>

extern "C" double ggml_vec_soft_max_f32(int, float *, const float *, float);
extern "C" void ggml_vec_silu_f32(int, float *, const float *);

extern "C" void bf16_dot(const uint16_t * a, const uint16_t * w, float * out, int n, int m, int k) {
    #pragma omp parallel for num_threads(4)
    for (int j = 0; j < m; ++j) {
        __m512 sums[16] = {};
        for (int d = 0; d < k; d += 32) {
            auto v = (__m512bh)_mm512_loadu_si512(w + j*k + d);
            for (int i = 0; i < n; ++i) {
                auto x = (__m512bh)_mm512_loadu_si512(a + i*k + d);
                sums[i] = _mm512_dpbf16_ps(sums[i], x, v);
            }
        }
        for (int i = 0; i < n; ++i) out[i*m+j] = _mm512_reduce_add_ps(sums[i]);
    }
}

extern "C" void grouped_dot(const float * a, const float * w, float * out,
                            int heads, int groups, int n, int m, int k, int lanes) {
    for (int h = 0; h < heads; ++h) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j) {
                __m512 parts[4] = {};
                for (int d = 0; d < k; d += 16) {
                    auto v = _mm512_loadu_ps(w + (h/groups*m+j)*k + d);
                    auto x = _mm512_loadu_ps(a + (h*n+i)*k + d);
                    auto & z = parts[d / 16 % lanes];
                    z = _mm512_fmadd_ps(x, v, z);
                }
                auto sum = n == 1 ? (parts[0] + parts[2]) + (parts[1] + parts[3]) : (parts[0] + parts[1]) + (parts[2] + parts[3]);
                out[(h*n+i)*m+j] = _mm512_reduce_add_ps(sum);
            }
        }
    }
}

extern "C" void rotate(float * a, int n, int heads, int k, int start, float base) {
    const float step = powf(base, -2.f/k);
    for (int i = 0; i < n; ++i) {
        float theta = i + start;
        for (int d = 0; d < k/2; ++d) {
            float c = cosf(theta), s = sinf(theta);
            for (int h = 0; h < heads; ++h) {
                float * row = a + (i*heads+h)*k;
                float x = row[d], y = row[d+k/2];
                row[d] = x*c - y*s;
                row[d+k/2] = x*s + y*c;
            }
            theta *= step;
        }
    }
}

extern "C" void softmax(float * a, int rows, int n, int width) {
    float scale = 1.f/sqrtf(width);
    for (int i = 0; i < rows; ++i) {
        float * row = a + n*i;
        for (int j = 0; j < n; ++j) row[j] *= scale;
        float max = *std::max_element(row, row+n);
        float inverse = 1.0/ggml_vec_soft_max_f32(n, row, row, max);
        for (int j = 0; j < n; ++j) row[j] *= inverse;
    }
}

extern "C" void silu(float * a, int n) {
    ggml_vec_silu_f32(n, a, a);
}

extern "C" void softcap(float * a, int n, float scale, float cap) {
    for (int i = 0; i < n; ++i) a[i] = tanhf((a[i]*scale)*(1.f/cap))*cap;
}

extern "C" void rms(float * a, int rows, int k, float eps) {
    for (int i = 0; i < rows; ++i) {
        float * row = a + i*k;
        double sum = 0;
        for (int j = 0; j < k; ++j) sum += row[j]*row[j];
        float mean = sum/k;
        float scale = 1.f/sqrtf(mean + eps);
        for (int j = 0; j < k; ++j) row[j] *= scale;
    }
}
