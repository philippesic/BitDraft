from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[2]))
from bitdraft.model.gguf_io import open_gguf
with open_gguf(D.parent/'layer-rescue/dual.gguf') as g:
    ts={t.name[10:]:t.n_bytes for t in g.tensors if t.name.startswith(('blk.4.ffn_gate.','blk.4.ffn_down.','blk.4.ffn_up.'))}
assert len(ts)==14,ts
print(ts)
base=sum(v for k,v in ts.items() if not k.endswith('.weight'))
for tag in ('w','g','u','d','gu','gd','ud','gud'):
    active={k:v for k,v in ts.items() if (k[0] in tag)==k.endswith('.weight') or k=='gate.w1ax_gain' and 'u' not in tag}
    diff=sum(active.values())-base
    print(tag,diff,round(diff/2**20,6),sorted(active))
    if tag=='gud': assert diff==173961216
