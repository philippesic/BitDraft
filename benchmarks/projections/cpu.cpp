#include "fixture.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __APPLE__
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#else
#include <immintrin.h>
#include <omp.h>
#endif

using namespace std;
using B = CodeByte __attribute__((vector_size(16)));
using H = short __attribute__((vector_size(16)));
using I = int __attribute__((vector_size(16)));

template <class T> T load(const void *p) {
    T v;
    memcpy(&v, p, sizeof(v));
    return v;
}

B lookup(B table, B index) {
#ifdef __APPLE__
    return vqtbl1q_s8(table, vreinterpretq_u8_s8(index));
#else
    return (B)_mm_shuffle_epi8((__m128i)table, (__m128i)index);
#endif
}

template <int half> H widen(B x) {
#ifdef __APPLE__
    return vmovl_s8(half ? vget_high_s8(x) : vget_low_s8(x));
#else
    return (H)_mm_cvtepi8_epi16(half ? _mm_srli_si128((__m128i)x, 8) : (__m128i)x);
#endif
}

template <int half> I extend32(H x) {
#ifdef __APPLE__
    return vmovl_s16(half ? vget_high_s16(x) : vget_low_s16(x));
#else
    return (I)_mm_cvtepi16_epi32(half ? _mm_srli_si128((__m128i)x, 8) : (__m128i)x);
#endif
}

struct Table {
    B low, high;
};

struct Matrix : Fixture {
    vector<unsigned char> tiles;
    vector<Table> tables;
    Matrix(FILE *w, FILE *f, bool down) : Fixture(w, f, down), tiles(bits.size()), tables(k * 2) {
        for (int r = 0; r < m; r++)
            for (int j = 0; j < k / 8; j++)
                tiles[(r / 16) * (k * 2) + 16 * j + r % 16] = bits[r * (k / 8) + j];
    }
    void store(int r, int t, int dot) {
        out[t * m + r] = (float(dot) * scale[r]) * beta + mid[r] * sums[t];
    }
    void prepare(int n) {
        for (int j = 0; j < k * n / 4; j++) {
            auto x = codes.data() + j * 4;
            for (int b = 0; b < 16; b++) {
                int s = 0;
                for (int i = 0; i < 4; i++)
                    s += ((b >> i) & 1) ? x[i] : -x[i];
                tables[j].low[b] = CodeByte(s);
                tables[j].high[b] = CodeByte((s - CodeByte(s)) / 256);
            }
        }
    }
    template <bool down> void tile(int r, int t) {
        H a{}, b{};
        I total[4]{};
        auto p = tiles.data() + r * k / 8;
        auto tab = tables.data() + t * k / 4;
        for (int j = 0; j < k / 8; j++) {
            B x = load<B>(p + 16 * j);
            B l = x & 15, h = (x >> 4) & 15;
            B u = lookup(tab[2 * j].low, l), v = lookup(tab[2 * j + 1].low, h);
            a += widen<0>(u) + widen<0>(v);
            b += widen<1>(u) + widen<1>(v);
            if constexpr (down) {
                B extra = lookup(tab[2 * j].high, l) + lookup(tab[2 * j + 1].high, h);
                a += widen<0>(extra) * 256;
                b += widen<1>(extra) * 256;
                if ((j & 31) == 31) {
                    total[0] += extend32<0>(a);
                    total[1] += extend32<1>(a);
                    total[2] += extend32<0>(b);
                    total[3] += extend32<1>(b);
                    a = H{};
                    b = H{};
                }
            }
        }
        if constexpr (!down) {
            total[0] = extend32<0>(a);
            total[1] = extend32<1>(a);
            total[2] = extend32<0>(b);
            total[3] = extend32<1>(b);
        }
        for (int i = 0; i < 16; i++)
            store(r + i, t, total[i / 4][i % 4]);
    }
    void run(int n, bool scalar, int workers) {
        if (!scalar)
            prepare(n);
        auto task = [&](int id) {
            for (int r = 16 * id; r < m; r += 16 * workers)
                for (int t = 0; t < n; t++) {
                    if (!scalar) {
                        if (k == 9216)
                            tile<true>(r, t);
                        else
                            tile<false>(r, t);
                    } else
                        for (int i = r; i < r + 16; i++) {
                            int dot = 0;
                            for (int j = 0; j < k; j++) {
                                int q = codes[t * k + j];
                                dot += (bits[i * (k / 8) + j / 8] >> (j % 8)) & 1 ? q : -q;
                            }
                            store(i, t, dot);
                        }
                }
        };
#ifdef __APPLE__
        dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
          task(int(i));
        });
#else
#pragma omp parallel for num_threads(workers)
        for (int i = 0; i < workers; i++)
            task(i);
#endif
    }
};

int main() {
    auto w = fopen("signs.bin", "rb"), f = fopen("fixture.bin", "rb");
    if (!w || !f)
        return 2;
    vector<Matrix> matrices;
    for (int i = 0; i < 18; i++)
        matrices.emplace_back(w, f, i % 3 == 2);
    for (int n : {4, 8})
        for (bool scalar : {true, false}) {
            vector<double> times;
            int count = 0;
            for (int rep = 0; rep < (scalar ? 4 : 14); rep++) {
                for (auto &x : matrices)
                    memset(x.out.data(), 255, 4 * x.m * n);
                auto start = chrono::steady_clock::now();
                for (auto &x : matrices)
                    x.run(n, scalar, 8);
                double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
                if (rep)
                    times.push_back(ms);
                count = 0;
                for (auto &x : matrices) {
                    if (memcmp(x.out.data(), x.expected.data(), 4 * n * x.m)) {
                        fprintf(stderr, "failed matrix %td n=%d scalar=%d\n", &x - matrices.data(), n,
                                scalar);
                        return 1;
                    }
                    count += n * x.m;
                }
            }
            sort(times.begin(), times.end());
            printf("%s n=%d exact=%d median_ms=%.4f samples_ms=", scalar ? "scalar" : "lookup", n, count,
                   times[times.size() / 2]);
            for (double v : times)
                printf("%.4f,", v);
            puts("");
            fflush(stdout);
        }
}
