#pragma once
#include <cstdio>
#include <cstdlib>
#include <vector>
using CodeByte = signed char;
struct Fixture {
    int m, k;
    std::vector<unsigned char> bits;
    std::vector<CodeByte> codes;
    std::vector<float> scale, mid, expected, out;

    float beta, sums[8];
    Fixture(FILE *w, FILE *f, bool down)
        : m(down ? 2560 : 9216), k(down ? 9216 : 2560), bits(m * k / 8), codes(k * 8), scale(m), mid(m),
          expected(m * 8), out(m * 8) {
        auto read = [](FILE *file, void *p, size_t bytes) {
            if (fread(p, 1, bytes, file) != bytes)
                abort();
        };
        read(w, bits.data(), bits.size());
        read(f, codes.data(), codes.size());
        read(f, scale.data(), 4 * m);
        read(f, mid.data(), 4 * m);
        read(f, &beta, 4);
        read(f, sums, sizeof(sums));
        read(f, expected.data(), 32 * m);
    }
};
