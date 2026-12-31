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
    int q4_last = 0;''')
change('        std::set<std::string> expected;\n        for (int i = 0; i < n_layer; ++i) {','''        if (variant == VARIANT_DFLASH2 && n_layer == 5 && w1ax_version == 2) {
            if (profile == "dflash2_ffn14_q4k_down") q4_last = 1;
            if (profile == "dflash2_ffn13_q4k_up_down") q4_last = 2;
            if (profile == "dflash2_ffn12_q4k_last") q4_last = 3;
        }
        std::set<std::string> expected;
        for (int i = 0; i < n_layer; ++i) {''')
change('        const std::string ffn_profile     =', '''        if (q4_last >= 1) expected.erase("blk.4.ffn_down.weight");
        if (q4_last >= 2) expected.erase("blk.4.ffn_up.weight");
        if (q4_last >= 3) expected.erase("blk.4.ffn_gate.weight");
        const std::string ffn_profile     =''')
change('            profile == ffn_profile ||','            q4_last || profile == ffn_profile ||')
change('        if (!binary) {\n            dense = create_tensor(tn(tensor, "weight", bid), { k, rows }, 0);','''        if (!binary || (q4_last && bid == 4 && !declared.count(tn(tensor, "weight", bid).str()))) {
            dense = create_tensor(tn(tensor, "weight", bid), { k, rows }, 0);
            if (q4_last && dense->type != GGML_TYPE_Q4_K) {
                throw std::runtime_error("DFlash mixed profile requires Q4_K at layer 4");
            }''')
change('        if (binary && w1ax_version == 2) {','        if (binary && w1ax_version == 2 && layer.ffn_up_w1a8.packed) {')
change('''        if (layer.ffn_up_w1a8.packed) {
            GGML_ASSERT(layer.ffn_gate_w1a8.packed && layer.ffn_down_w1a8.packed);''','''        if (layer.ffn_gate_w1a8.packed) {
            GGML_ASSERT(layer.ffn_up_w1a8.packed || layer.ffn_up);
            GGML_ASSERT(layer.ffn_down_w1a8.packed || layer.ffn_down);''')
change('= project(layer.ffn_up_w1a8,', '= layer.ffn_up ? build_lora_mm(layer.ffn_up, cur) : project(layer.ffn_up_w1a8,')
change('= pack(mul, layer.ffn_down_w1a8,', '= layer.ffn_down ? nullptr : pack(mul, layer.ffn_down_w1a8,')
change('= project(layer.ffn_down_w1a8,', '= layer.ffn_down ? build_lora_mm(layer.ffn_down, mul) : project(layer.ffn_down_w1a8,')
(D/'loader.patch').write_text(''.join(difflib.unified_diff(model.read_text().splitlines(True),s.splitlines(True),'a/src/models/dflash.cpp','b/src/models/dflash.cpp')))
for name in ['lib','probe']:
    U=D/name
    U.mkdir()
    if name=='probe':
        change('        if (layer.ffn_gate_w1a8.packed) {', '''        if (layer.ffn_up) rescue_q(layer.ffn_up);
        if (layer.ffn_gate) rescue_q(layer.ffn_gate);
        if (layer.ffn_down) rescue_q(layer.ffn_down);
        if (layer.ffn_gate_w1a8.packed) {''')
        s='extern "C" void rescue_q(const struct ggml_tensor *);\n'+s
    (U/model.name).write_text(s)
    assert unity.read_text().count(str(model))==1
    (U/unity.name).write_text(unity.read_text().replace(str(model),str(U/model.name)))
    library('libllama',str(unity.relative_to(B))+'.o',U/unity.name,model.parent)
