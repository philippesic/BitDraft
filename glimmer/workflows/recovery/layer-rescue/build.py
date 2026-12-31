from pathlib import Path
import os,sys
D=Path(__file__).resolve().parent
R=D.parent
P=R/'first-miss'
B=R/'integrated/build'
U=D/'lib'
U.mkdir(exist_ok=True)
exec((P/'build.py').read_text().split('def trace():')[0])
exec('def library('+ (P/'unary_build.py').read_text().split('def library(')[1].split('\nlibrary("libllama"')[0])
model=B.parent/'src/src/models/dflash.cpp'
unity=B/'src/CMakeFiles/llama.dir/Unity/unity_2_cxx.cxx'
s=model.read_text()
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change('    auto load_binary = [&]', '''    const char * restore = getenv("RESCUE_LAYER");
    const int selected = restore ? atoi(restore) : -1;
    GGML_ASSERT(!restore || (binary && selected>=0 && selected<5));
    auto load_binary = [&]''')
change('|| ml->get_tensor_meta(name.c_str()) || !pm', '|| (!!ml->get_tensor_meta(name.c_str()) != !!restore) || !pm')
change('        dense = nullptr;\n    };','''        dense = restore ? create_tensor(tn(tensor, "weight", bid), { k, rows }, 0) : nullptr;
        if (restore) GGML_ASSERT(dense->type==GGML_TYPE_Q4_K);
        if (bid==selected) packed.packed = nullptr;
    };''')
change('        if (layer.ffn_up_w1a8.packed) {', """        if (!layer.ffn_up_w1a8.packed) {
            rescue_q(layer.ffn_up);
            rescue_q(layer.ffn_gate);
            rescue_q(layer.ffn_down);
        }
        if (layer.ffn_up_w1a8.packed) {""")
(U/model.name).write_text('extern "C" void rescue_q(const struct ggml_tensor *);\n'+s)
(U/'dflash2.cpp').write_bytes((P/'unary/dflash2.cpp').read_bytes())
s=unity.read_text()
for name in ('dflash.cpp','dflash2.cpp'):
    change(str(model.parent/name),str(U/name))
(U/unity.name).write_text(s)
s=(P/'unary/speculative.cpp').read_text()
change('            if (dense) result.clear();','''            if (dense) {
                rescue_rank(data,lattice+n_embd_dec+272);
                result.clear();
            }''')
(U/'speculative.cpp').write_text('extern "C" void rescue_rank(const int *, const float *);\n'+s)
library('libllama',str(unity.relative_to(B))+'.o',U/unity.name,model.parent)
library('libllama-common','common/CMakeFiles/llama-common.dir/speculative.cpp.o',U/'speculative.cpp',B.parent/'src/common')
exec('def activation():'+ (P/'build.py').read_text().split('def activation():')[1].split('if __name__')[0].replace('act.cu','witness.cu').replace('act.so','witness.so'))
activation()
