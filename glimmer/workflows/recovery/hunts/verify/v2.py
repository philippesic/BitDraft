from pathlib import Path
p=Path('src/ggml/src/ggml-cuda/mm.cu')
s=Path('v1.cu').read_text().replace('#include <cctype>',Path('kernel').read_text()+'#include <cctype>')
s=s.replace('src0->type != GGML_TYPE_IQ4_XS && ne01 % 2 == 0) {','''ne01 % 2 == 0) {
                if (cap >= 8 && ne11 % 4 == 0 && dc_wide_launch(ctx, src0, src1, dst, cap == 8 && ne11 % 8 == 0 ? 8 : 4)) {
                    return false;
                }''')
p.write_text(s)
