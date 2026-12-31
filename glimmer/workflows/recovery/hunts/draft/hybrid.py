from pathlib import Path
import sys
s=Path('../../native/src/ggml/src/ggml-cuda/w1a1.cu').read_text()
s=s.replace('template <int SPLIT, bool UNSIGNED>', '''template<int TILES>
__device__ __forceinline__ uint32_t expand_signs(uint32_t nibble) {
    if constexpr (TILES == 2) {
        return 0xffffffffu - 0xfeu * spread_u8(nibble);
    }
    return spread_s8(nibble);
}

template <int SPLIT, bool UNSIGNED>''',1)
for begin,end in [('wide_imma_n(', 'static __global__ void exec_joint_dot'),('wide_imma_swiglu_pack_n(', 'static __global__ void w1ax_finish')]:
 a=s.index(begin)
 b=s.index(end,a)
 t=s[a:b].replace('spread_s8(', 'expand_signs<TILES>(').replace('tok_ok[tile] ? *', '(TILES == 2 || tok_ok[tile]) ? *')
 s=s[:a]+t+s[b:]
s=s.replace('wide_imma_swiglu_pack_n<4, 2><<<(unsigned) ((m + 15) / 16), 128','wide_imma_swiglu_pack_n<2, 2><<<(unsigned) ((m + 15) / 16), 64')
if 'down' in sys.argv:
 s=s.replace('wide_imma_n<4,2,false><<<(unsigned)((m+15)/16),128','wide_imma_n<2,2,false><<<(unsigned)((m+15)/16),64')
Path('w1a1.cu').write_text(s)
