from pathlib import Path
s=Path('load/w1a1.cu').read_text()
i=s.index('template <int SPLIT, int TILES, bool UNSIGNED>')
j=s.index('static __global__ void exec_joint_dot',i)
s=s[:i]+s[i:j].replace('2 * s - code_sums[token]', '2 * s - __float2int_rn(__fdiv_rn(sums[token], act_scales[token]))')+s[j:]
a=s.index('wide_imma_swiglu_pack_n(')
b=s.index('static __global__ void w1ax_finish',a)
s=s[:a]+s[a:b].replace('spread_s8(', 'spread_u8(').replace('const float up_v =', '''const int sum = __float2int_rn(__fdiv_rn(sums[token], act_scales[token]));
            su = 2 * su - sum;
            sg = 2 * sg - sum;
            const float up_v =''')+s[b:]
s=s.replace('wide_imma_n<4,4,false>', 'wide_imma_n<4,4,true>').replace('wide_imma_n<4,2,false>', 'wide_imma_n<4,2,true>')
Path('w1a1.cu').write_text(s)
