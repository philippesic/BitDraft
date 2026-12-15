
#pragma clang fp contract(off)

struct bitdraft_params {
    uint k, n, m, bits;
    float inv, beta;
    uint has_gain, has_mid;
};

kernel void kernel_bitdraft_pack(
        constant bitdraft_params & p,
        device const float * x,
        device const float * gain,
        device char * q,
        uint t [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int partial[8];
    int sum = 0;
    int limit = (1 << (p.bits - 1)) - 1;
    for (uint i = tid; i < p.k; i += 256) {
        float a = x[t*p.k + i] * (p.has_gain ? gain[i] : 1.0f);
        int code = int(rint(clamp(a*p.inv, -float(limit), float(limit))));
        q[t*p.k + i] = char(code);
        sum += code;
    }
    int part = simd_sum(sum);
    if (lane == 0) partial[tid/32] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int total = 0;
        for (uint i = 0; i < 8; ++i) total += partial[i];
        device float * scales = (device float *)(q + p.n*p.k);
        scales[t] = p.beta;
        scales[p.n + t] = float(total)*p.beta;
    }
}

kernel void kernel_bitdraft_planes(
        constant bitdraft_params & p,
        device const char * q,
        device uint * planes,
        uint lane [[thread_index_in_simdgroup]],
        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.k*p.n) return;
    uint code = uint(int(q[tid]) + (1 << (p.bits - 1)));
    for (uint b = 0; b < p.bits; ++b) {
        uint mask = simd_sum(((code >> b) & 1u) << lane);
        if (lane == 0) planes[(tid/p.k*p.bits + b)*(p.k/32) + tid%p.k/32] = mask;
    }
}

template<int bits, bool direct>
kernel void kernel_bitdraft_project(
        constant bitdraft_params & p,
        device const uint * weights,
        device const float * scales,
        device const float * mid,
        device const char * q,
        device const uint * planes,
        device float * y,
        uint lane [[thread_index_in_simdgroup]],
        uint2 tid [[thread_position_in_grid]]) {
    uint row = tid.x/32, first = tid.y*4;
    if (row >= p.m) return;
    int sums[4] = {};
    int ones = 0;
    for (uint j = lane; j < p.k/32; j += 32) {
        uint w = weights[row*(p.k/32) + j];
        ones += popcount(w);
        for (uint s = 0; s < 4; ++s) {
            uint t = min(first+s, p.n-1);
            if (direct) {
                for (uint i = 0; i < 32; ++i) {
                    int value = q[t*p.k + 32*j + i];
                    sums[s] += ((w >> i) & 1) ? value : -value;
                }
            } else {
                for (uint b = 0; b < bits; ++b)
                    sums[s] += popcount(w ^ planes[(t*bits+b)*(p.k/32)+j]) << b;
            }
        }
    }
    int bias = int(p.k << (bits-1)) - simd_sum(ones);
    device const float * factors = (device const float *)(q+p.n*p.k);
    for (uint s = 0; s < 4; ++s) {
        uint t = first+s;
        int total = simd_sum(sums[s]);
        int dot = direct ? total : bias-total;
        if (lane == 0 && t < p.n) {
            float value = (float(dot)*scales[row])*factors[t];
            y[t*p.m+row] = p.has_mid ? value + mid[row]*factors[p.n+t] : value;
        }
    }
}

typedef decltype(kernel_bitdraft_project<4, false>) bitdraft_project_t;
template [[host_name("kernel_bitdraft_a4")]] kernel bitdraft_project_t kernel_bitdraft_project<4, false>;
template [[host_name("kernel_bitdraft_a8")]] kernel bitdraft_project_t kernel_bitdraft_project<8, false>;
template [[host_name("kernel_bitdraft_direct")]] kernel bitdraft_project_t kernel_bitdraft_project<8, true>;
