from pathlib import Path
D=Path(__file__).resolve().parent
L=D.parent/'layer-rescue'
P=D.parent/'first-miss'
U=D/'lib'
U.mkdir(exist_ok=True)
exec((P/'build.py').read_text().split('def trace():')[0])
exec('def library('+ (P/'unary_build.py').read_text().split('def library(')[1].split('\nlibrary("libllama"')[0])
model=B.parent/'src/src/models/dflash.cpp'
unity=B/'src/CMakeFiles/llama.dir/Unity/unity_2_cxx.cxx'
s=(L/'lib/dflash.cpp').read_text()
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change('getenv("RESCUE_LAYER")','getenv("RESCUE_MASK")')
change('!restore || (binary && selected>=0 && selected<5)','restore && binary && selected>=0 && selected<8')
change('        if (bid==selected) packed.packed = nullptr;', '''        const int bit = tensor==LLM_TENSOR_FFN_GATE ? 1 : tensor==LLM_TENSOR_FFN_UP ? 2 : 4;
        if (bid!=4 || !(selected & bit)) dense = nullptr;''')
change('''        if (!layer.ffn_up_w1a8.packed) {
            rescue_q(layer.ffn_up);
            rescue_q(layer.ffn_gate);
            rescue_q(layer.ffn_down);
        }''','''        if (layer.ffn_up) rescue_q(layer.ffn_up);
        if (layer.ffn_gate) rescue_q(layer.ffn_gate);
        if (layer.ffn_down) rescue_q(layer.ffn_down);''')
for p in ('up','gate','down'):
    name='project(layer.ffn_'+p+'_w1a8,'
    inp='mul' if p=='down' else 'cur'
    change(name, f'layer.ffn_{p} ? build_lora_mm(layer.ffn_{p}, {inp}) : '+name)
(U/model.name).write_text(s)
s=(L/'lib'/unity.name).read_text()
change(str(L/'lib'/model.name),str(U/model.name))
(U/unity.name).write_text(s)
library('libllama',str(unity.relative_to(B))+'.o',U/unity.name,model.parent)
