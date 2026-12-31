import difflib
from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parent/'first-miss'
exec((P/'build.py').read_text().split('def trace():')[0])
exec('def library('+ (P/'unary_build.py').read_text().split('def library(')[1].split('\nlibrary("libllama"')[0])
model=B.parent/'src/src/models/dflash.cpp'
unity=B/'src/CMakeFiles/llama.dir/Unity/unity_2_cxx.cxx'
s=model.read_text()
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change('    std::set<std::string> declared;', '''    std::set<std::string> declared;
    bool q4_last = false;''')
change('        std::set<std::string> expected;\n        for (int i = 0; i < n_layer; ++i) {','''        q4_last = variant == VARIANT_DFLASH2 && n_layer == 5 && w1ax_version == 2 &&
            profile == "dflash2_ffn12_q4k_last";
        std::set<std::string> expected;
        for (int i = 0; i < n_layer - (q4_last ? 1 : 0); ++i) {''')
change('            profile == ffn_profile ||','            q4_last || profile == ffn_profile ||')
change('        if (!binary) {\n            dense = create_tensor(tn(tensor, "weight", bid), { k, rows }, 0);','''        if (!binary || (q4_last && bid == 4)) {
            dense = create_tensor(tn(tensor, "weight", bid), { k, rows }, 0);
            if (q4_last && dense->type != GGML_TYPE_Q4_K) {
                throw std::runtime_error("DFlash mixed profile requires Q4_K at layer 4");
            }''')
change('        if (binary && w1ax_version == 2) {','        if (binary && w1ax_version == 2 && layer.ffn_up_w1a8.packed) {')
(D/'loader.patch').write_text(''.join(difflib.unified_diff(model.read_text().splitlines(True),s.splitlines(True),'a/src/models/dflash.cpp','b/src/models/dflash.cpp')))
for name in ['lib','probe']:
    U=D/name
    U.mkdir()
    if name=='probe':
        change('        if (layer.ffn_up_w1a8.packed) {', '''        if (!layer.ffn_up_w1a8.packed) {
            rescue_q(layer.ffn_up);
            rescue_q(layer.ffn_gate);
            rescue_q(layer.ffn_down);
        }
        if (layer.ffn_up_w1a8.packed) {''')
        s='extern "C" void rescue_q(const struct ggml_tensor *);\n'+s
    (U/model.name).write_text(s)
    assert unity.read_text().count(str(model))==1
    (U/unity.name).write_text(unity.read_text().replace(str(model),str(U/model.name)))
    library('libllama',str(unity.relative_to(B))+'.o',U/unity.name,model.parent)
