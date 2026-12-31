import run, numpy as np
from bitdraft.model.gguf_io import open_gguf

with open_gguf(run.R / "raw-head/v1/w1a8-Q4_K.gguf") as g:
    gains = [t for t in g.tensors if "gain" in t.name]
    assert len(gains) == 10 and all(np.all(t.data == 1) for t in gains)
    bits = [f.contents() for k, f in g.fields.items() if k.endswith(".bits")]
    assert bits == [8] * 15
    print("PASS", len(gains), "unit gain vectors,", len(bits), "A8 matrices")
