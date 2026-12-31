from pathlib import Path
s=Path('../../native/src/ggml/src/ggml-cuda/top-k.cu').read_text()
i=s.index('    __shared__ int histogram',s.index('static __global__ void top_k_radix_select'))
j=s.index('\n}',i)
s=s[:i]+'''    constexpr int width = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = NBINS / width;
    static_assert(BLOCK_SIZE == NBINS && NBINS % width == 0);
    __shared__ int totals[nwarps];
    const int lane = tid % width;
    const int warp = tid / width;

    int count = 0;
    const int * base = block_histograms + (size_t) row * blocks_per_row * NBINS + tid;
    if (blocks_per_row == 64) {
#pragma unroll
        for (int b = 0; b < 64; ++b) {
            count += base[b * NBINS];
        }
    } else {
        for (int b = 0; b < blocks_per_row; ++b) {
            count += base[b * NBINS];
        }
    }
    top_k_radix_state state = states[row];
    int suffix = count;
#pragma unroll
    for (int d = 1; d < width; d *= 2) {
        const int next = ggml_cuda_shfl(suffix, (lane + d) % width);
        if (lane + d < width) {
            suffix += next;
        }
    }
    if (lane == 0) {
        totals[warp] = suffix;
    }
    __syncthreads();
#pragma unroll
    for (int w = 1; w < nwarps; ++w) {
        if (w > warp) {
            suffix += totals[w];
        }
    }
    if (suffix >= state.rank && suffix - count < state.rank) {
        state.rank -= suffix - count;
        state.prefix |= (uint32_t) tid << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }'''+s[j:]
Path('top-k.cu').write_text(s)
s=s.replace('    const int blocks_per_row = (int)', '''    if (getenv("BITDRAFT_TRACE_TOPK")) {
        fprintf(stderr, "parallel radix ncols=%d rows=%lld k=%d\\\\n", ncols, (long long) nrows, k);
    }
    const int blocks_per_row = (int)''')
Path('top-k.cu').write_text(s)
