#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using Byte = std::uint8_t;
using File = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
using Arena = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

void require(bool ok, const std::string & reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

float half(const Byte * p) {
    ggml_fp16_t bits;
    std::memcpy(&bits, p, sizeof(bits));
    return ggml_fp16_to_fp32(bits);
}

int bit(const Byte * plane, int i) {
    return (plane[i / 8] >> (i % 8)) & 1;
}

void grouped(const Byte * src, float * dst, int groups, int bits) {
    for (int g = 0; g < groups; ++g) {
        const float scale = half(src);
        const float offset = half(src + 2);
        for (int i = 0; i < 128; ++i) {
            int code = 0;
            for (int plane = 0; plane < bits; ++plane) {
                code |= bit(src + 4 + 16 * plane, i) << plane;
            }
            dst[g * 128 + i] = code * scale + offset;
        }
        src += 4 + 16 * bits;
    }
}

void fusion(const Byte * src, float * dst) {
    for (int g = 0; g < 80; ++g, src += 20) {
        for (int i = 0; i < 128; ++i) {
            dst[g * 128 + i] = (2 * bit(src + 4, i) - 1) * half(src) + half(src + 2);
        }
    }
    for (int g = 80; g < 100; ++g, src += 40) {
        for (int i = 0; i < 128; ++i) {
            const float a = (2 * bit(src + 8, i) - 1) * half(src);
            const float b = (2 * bit(src + 24, i) - 1) * half(src + 2);
            dst[g * 128 + i] = a + b + half(src + 4);
        }
    }
    grouped(src, dst + 5 * 2560, 40, 3);
    src += 40 * 52;
    ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(src, dst + 7 * 2560, 2560);
    src += 1440;
    for (int tap = 0; tap < 7; ++tap) {
        dst[tap * 2560] += half(src + 2 * tap);
    }
    dst[6 * 2560 + 1] += half(src + 14);
}

struct Layout {
    int rows;
    int columns;
    int bits;
    int residuals;

    int stride() const {
        return bits == 0 ? 5936 : columns / 128 * (4 + 16 * bits) + (residuals ? 8 : 0);
    }
};

Layout layout(const std::string & name) {
    if (name == "fc.weight") return {2560, 20480, 0, 8};
    constexpr std::array<int, 6> value_bits = {4, 3, 2, 2, 2, 3};
    for (int layer = 0; layer < 6; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".attn_";
        if (name == prefix + "q.weight") return {4096, 2560, 2, 2};
        if (name == prefix + "k.weight") return {1024, 2560, 2, 3};
        if (name == prefix + "v.weight") return {1024, 2560, value_bits[layer], 3};
        if (name == prefix + "output.weight") return {2560, 4096, layer < 3 ? 3 : 2, 0};
    }
    throw std::runtime_error("Unexpected packed tensor " + name);
}

ggml_tensor * expand(ggml_context * arena, const ggml_tensor * packed) {
    const Layout spec = layout(packed->name);
    require(packed->ne[0] == spec.stride() && packed->ne[1] == spec.rows &&
            packed->ne[2] == 1 && packed->ne[3] == 1, "Invalid shape for " + std::string(packed->name));
    auto * matrix = ggml_new_tensor_2d(arena, GGML_TYPE_F32, spec.columns, spec.rows);
    ggml_set_name(matrix, packed->name);
    for (int row = 0; row < spec.rows; ++row) {
        const auto * src = static_cast<const Byte *>(packed->data) + row * spec.stride();
        auto * dst = static_cast<float *>(matrix->data) + row * spec.columns;
        if (spec.bits == 0) {
            fusion(src, dst);
        } else {
            grouped(src, dst, spec.columns / 128, spec.bits);
            if (spec.residuals) {
                const auto * tail = src + spec.stride() - 8;
                dst[0] += half(tail);
                if (spec.residuals == 3) dst[177] += half(tail + 2);
                dst[850] += half(tail + 2 * (spec.residuals - 1));
            }
        }
        require(std::all_of(dst, dst + spec.columns, [](float x) { return std::isfinite(x); }),
                "Nonfinite coefficient in " + std::string(packed->name));
    }
    return matrix;
}

void convert(const char * source, const char * target) {
    ggml_context * data = nullptr;
    File input(gguf_init_from_file(source, {false, &data}), gguf_free);
    Arena loaded(data, ggml_free);
    require(input && loaded, "Could not open input GGUF");
    const auto version = gguf_find_key(input.get(), "dflash.wsp.version");
    require(version >= 0 && gguf_get_kv_type(input.get(), version) == GGUF_TYPE_UINT32 &&
            gguf_get_val_u32(input.get(), version) == 1, "Expected BitDraft WSP version 1");
    constexpr std::size_t weights = 6 * (4096 + 1024 + 1024 + 4096) * 2560 + 2560 * 20480;
    Arena expanded(ggml_init({weights * sizeof(float) + 25 * ggml_tensor_overhead(), nullptr, false}), ggml_free);
    File output(gguf_init_empty(), gguf_free);
    require(expanded && output, "Failed to allocate expansion");
    gguf_set_kv(output.get(), input.get());
    gguf_remove_key(output.get(), "dflash.wsp.version");
    int count = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(input.get()); ++i) {
        const auto * name = gguf_get_tensor_name(input.get(), i);
        auto * tensor = ggml_get_tensor(loaded.get(), name);
        require(tensor != nullptr, "Missing GGUF tensor");
        if (tensor->type == GGML_TYPE_I8) {
            tensor = expand(expanded.get(), tensor);
            ++count;
        }
        gguf_add_tensor(output.get(), tensor);
    }
    require(count == 25, "Expected 25 packed WSP matrices");
    auto * file = std::fopen(target, "wbx");
    require(file != nullptr, "Choose a new, writable output path");
    const bool ok = gguf_write_to_file_ptr(output.get(), file, false);
    const bool closed = std::fclose(file) == 0;
    if (!ok || !closed) {
        std::remove(target);
        throw std::runtime_error("Could not write complete output");
    }
    std::cout << count << " matrices expanded, " << weights << " coefficients\n";
}
}

int main(int argc, char ** argv) {
    try {
        require(argc == 3, "Usage: expand WSP.gguf reference.gguf");
        convert(argv[1], argv[2]);
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
