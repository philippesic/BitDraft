from pathlib import Path
import sys,re
s=Path('../../native/src/ggml/src/ggml-cuda/w1a1.cu').read_text()
if 'mad' in sys.argv:
 s=s.replace('((spread_u8(nibble) ^ 0x01010101u) * 0xfeu) | 0x01010101u','0xffffffffu - 0xfeu * spread_u8(nibble)')
if 'load' in sys.argv:
 s=re.sub(r'tok_ok\[tile\] \? (\*.*?token_codes\[tile\].*?) : 0u;',r'\1;',s)
if 'full' in sys.argv:
 s=s.replace('const int tok = tile * 8 + group;', 'const int tok = tile * 8 + group;').replace('tok_ok[tile] = tok < n;', 'tok_ok[tile] = true;')
if 'split' in sys.argv:
 s=s.replace('wide_imma_swiglu_pack_n<4, 2><<<(unsigned) ((m + 15) / 16), 128','wide_imma_swiglu_pack_n<2, 2><<<(unsigned) ((m + 15) / 16), 64')
Path('w1a1.cu').write_text(s)
