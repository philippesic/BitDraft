import hashlib, json, struct, sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[2]))
from bitdraft.model.gguf_io import open_gguf
assert __debug__
R=D.parent/'raw-head/v1'
W=R/'w1a8-Q4_K.gguf'
Q=R/'matched-Q4_K.gguf'
pr='dflash.w1ax.profile'
arr='dflash.w1ax.tensors'
cfg='dflash.w1ax.config_hash'
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def fields(g):
    return {k:bytes(v.raw_kv) for k,v in g.fields.items() if not k.startswith("GGUF.")}
def sig(t):
    return (t.tensor_type.name, t.shape.tolist(), t.n_bytes, hashlib.sha256(t.data).hexdigest())
def string(s):
    x=s.encode()
    return struct.pack('<Q',len(x))+x
def kv(k,s):
    return string(k)+struct.pack('<I',8)+string(s)
def save(fields,ts):
    with H.open('xb') as f:
        f.write(struct.pack('<4sIQQ',b'GGUF',3,len(ts),len(fields)))
        for v in fields.values(): f.write(v)
        offset=0
        for t in ts:
            f.write(string(t.name)+struct.pack('<I',len(t.shape))+t.shape.astype('<u8').tobytes()+struct.pack('<IQ',t.tensor_type.value,offset))
            assert t.n_bytes%32==0
            offset+=t.n_bytes
        f.write(bytes(-f.tell()%32))
        for t in ts: f.write(t.data)
def weights(layers):
    return {f'blk.{i}.ffn_{p}.weight' for i in layers for p in ('down','gate','up')}
def packed(names):
    return {n[:-6]+s for n in names for s in ('w1a1_packed','w1a1_scale','w1ax_midpoint','w1ax_gain') if not (s=='w1ax_gain' and n.endswith('up.weight'))}
assert digest(R/'manifest.json')=='c2dab91f4d21df8beced6ccab46c88a8362942a7ce2995e9780b3d03b960990b'
pins=json.loads((R/'manifest.json').read_bytes())
for path in W,Q: assert digest(path)==pins[path.stem]['sha256']
with open_gguf(W) as w,open_gguf(Q) as q:
    ws={t.name:t for t in w.tensors}
    qs={t.name:t for t in q.tensors}
    common=set(ws)&set(qs)
    assert len(common)==66 and ws.keys()-common==packed(weights(range(5))) and qs.keys()-common==weights(range(5))
    assert all(sig(ws[n])==sig(qs[n]) for n in common)
    meta=fields(w)
    assert w.fields[arr].contents()==sorted(weights(range(5)))
    assert all(w.fields[k].contents()==0. for k in ('dflash.logit_scale','dflash.final_logit_softcapping'))
    assert w.fields['dflash.selector_softcap_after_correction'].contents() is False
    for part,count in [('down',118),('up_down',116),('last',113)]:
        meta=fields(w)
        profile=f'dflash2_ffn{dict(down=14,up_down=13,last=12)[part]}_q4k_{part}'
        H=(D.parent/'compact-hybrid' if part=='last' else D)/f'w1a8-{part}-Q4_K.gguf'
        dense=weights([4]) if part=='last' else {f'blk.4.ffn_{p}.weight' for p in part.split('_')}
        drop={n[:-6]+'w1ax.'+k for n in dense for k in ('bits','mode','clip')}
        for k in drop: del meta[k]
        names=sorted(weights(range(5))-dense)
        meta[pr]=kv(pr,profile)
        meta[arr]=string(arr)+struct.pack('<IIQ',9,8,len(names))+b''.join(map(string,names))
        recipe=dict(profile=profile,packed=names,w1=digest(W),q4=digest(Q))
        meta[cfg]=kv(cfg,hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest())
        ts=[t for t in w.tensors if t.name not in packed(dense)]+[t for t in q.tensors if t.name in dense]
        if sys.argv[1:] == ['build'] and part!='last': save(meta,ts)
        with open_gguf(H) as h:
            assert fields(h)==meta
            assert h.fields[arr].contents()==names and h.fields[pr].contents()==profile
            assert {t.name for t in h.tensors}==common|packed(names)|dense
            assert len(h.tensors)==count
            offset=h.data_offset
            for a,t in zip(h.tensors,ts,strict=True):
                assert a.data_offset==offset and a.name==t.name and sig(a)==sig(t)
                if a.name in dense: assert a.tensor_type.name=='Q4_K'
                offset+=a.n_bytes
                print('matched' if a.name in dense else 'w1',a.name,*sig(a))
            assert offset==H.stat().st_size
            for p,g in [(W,w),(H,h),(Q,q)]:
                print(p.name,p.stat().st_size,g.data_offset,p.stat().st_size-g.data_offset,digest(p))
            print('MIX_PASS raw head, 66 common, contiguous and exact',len(packed(names)),len(dense),count,profile)
