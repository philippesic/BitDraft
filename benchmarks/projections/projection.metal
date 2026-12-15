#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;

template <int N, int bits>
void project(device const uint *w, device const uint *q, device const float *affine, device float *y,
             constant uint2 &shape, uint lane, uint row) {
    const uint m = shape.x, k = shape.y;
    if (row >= m)
        return;

    uint sums[N] = {};
    uint ones = 0;
    for (uint j = lane; j < k / 32; j += 32) {
        uint b = w[row * (k / 32) + j];
        ones += popcount(b);
        for (uint t = 0; t < N; t++) {
            for (uint bit = 0; bit < bits; bit++)
                sums[t] += popcount(b ^ q[(t * bits + bit) * (k / 32) + j]) << bit;
        }
    }
    uint offset = (k << (bits - 1)) - simd_sum(ones);
    for (int t = 0; t < N; t++) {
        int dot = int(offset) - int(simd_sum(sums[t]));
        if (lane == 0)
            y[t * m + row] =
                (float(dot) * affine[row]) * affine[2 * m] + affine[m + row] * affine[2 * m + 1 + t];
    }
}
kernel void batch4a4(device const uint *w [[buffer(0)]], device const uint *q [[buffer(1)]],
                     device const float *affine [[buffer(2)]], device float *y [[buffer(3)]],
                     constant uint2 &shape [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],
                     uint tid [[thread_position_in_grid]]) {
    project<4, 4>(w, q, affine, y, shape, lane, tid / 32);
}
kernel void batch4a8(device const uint *w [[buffer(0)]], device const uint *q [[buffer(1)]],
                     device const float *affine [[buffer(2)]], device float *y [[buffer(3)]],
                     constant uint2 &shape [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],
                     uint tid [[thread_position_in_grid]]) {
    project<4, 8>(w, q, affine, y, shape, lane, tid / 32);
}
kernel void batch8a4(device const uint *w [[buffer(0)]], device const uint *q [[buffer(1)]],
                     device const float *affine [[buffer(2)]], device float *y [[buffer(3)]],
                     constant uint2 &shape [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],
                     uint tid [[thread_position_in_grid]]) {
    project<8, 4>(w, q, affine, y, shape, lane, tid / 32);
}
kernel void batch8a8(device const uint *w [[buffer(0)]], device const uint *q [[buffer(1)]],
                     device const float *affine [[buffer(2)]], device float *y [[buffer(3)]],
                     constant uint2 &shape [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],
                     uint tid [[thread_position_in_grid]]) {
    project<8, 8>(w, q, affine, y, shape, lane, tid / 32);
}
kernel void planes(device const char *q [[buffer(0)]], device uint *a [[buffer(1)]],
                   constant uint2 &shape [[buffer(2)]], uint lane [[thread_index_in_simdgroup]],
                   uint tid [[thread_position_in_grid]]) {
    uint k = shape.y;
    uint bits = k == 2560 ? 4 : 8;
    uint code = uint(int(q[tid]) + (1 << (bits - 1)));
    for (uint b = 0; b < bits; b++) {
        uint word = simd_sum(((code >> b) & 1u) << lane);
        if (lane == 0)
            a[(tid / k * bits + b) * (k / 32) + (tid % k) / 32] = word;
    }
}
