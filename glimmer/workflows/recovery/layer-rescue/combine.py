import hashlib,struct,sys,re
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[2]))
from bitdraft.model.gguf_io import open_gguf
R=D.parent/'raw-head/v1'
out=D/'dual.gguf'
def field(g):
    return {k:bytes(v.raw_kv) for k,v in g.fields.items() if not k.startswith("GGUF.")}
def fingerprint(t):
    return t.tensor_type.name,tuple(t.shape.tolist()),hashlib.sha256(t.data).hexdigest()
with open_gguf(R/'w1a8-Q4_K.gguf') as w,open_gguf(R/'matched-Q4_K.gguf') as q:
    names={t.name for t in w.tensors}
    dense=[t for t in q.tensors if t.name not in names]
    assert len(dense)==15 and all(t.tensor_type.name=='Q4_K' and re.fullmatch(r'blk\.[0-4]\.ffn_(gate|up|down)\.weight',t.name) for t in dense)
    tensors=w.tensors+dense
    fields=field(w)
    if not out.exists():
        with out.open('xb') as f:
            f.write(struct.pack('<4sIQQ',b'GGUF',3,len(tensors),len(fields)))
            for v in fields.values(): f.write(v)
            offset=0
            for t in tensors:
                f.write(struct.pack('<Q',len(t.name))+t.name.encode()+struct.pack('<I',len(t.shape))+t.shape.astype('<u8').tobytes()+struct.pack('<IQ',t.tensor_type.value,offset))
                assert t.n_bytes%32==0
                offset+=t.n_bytes
            f.write(bytes(-f.tell()%32))
            for t in tensors: f.write(t.data)
    with open_gguf(out) as g:
        assert field(g)==fields and len(g.tensors)==136
        for t,t2 in zip(tensors,g.tensors,strict=True):
            assert t.name==t2.name and fingerprint(t)==fingerprint(t2)
        assert g.data_offset+sum(t.n_bytes for t in tensors)==out.stat().st_size
        print('dual',out.stat().st_size,'121 identical W1 tensors, 15 matched Q4_K appended')
    for j in range(5):
        size=lambda ts:sum(t.n_bytes for t in ts if re.match(rf'blk\.{j}\.ffn_(gate|up|down)\.',t.name))
        print(j,size(w.tensors),size(q.tensors),size(q.tensors)-size(w.tensors))
