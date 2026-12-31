import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
R = D.parent
I = R / "integrated"
RAW = R / "raw-head/v1"
sys.path.insert(0, str(D.parents[2]))
from bitdraft.model.gguf_io import open_gguf

assert __debug__
def digest(data):
    return hashlib.sha256(data).hexdigest()

def inspect(path, pin=None):
    with open_gguf(path) as g, path.open("rb") as f:
        header = f.read(g.data_offset)
        fields = {k: digest(v.raw_kv) for k, v in g.fields.items() if not k.startswith("GGUF.")}
        if pin:
            assert len(header) == pin["header_bytes"] and len(g.tensors) == pin["tensors"]
            assert path.stat().st_size == pin["bytes"]
            old = bytearray(header)
            for k, value in (("dflash.logit_scale", 0.19611613513818404), ("dflash.final_logit_softcapping", 20.)):
                field = g.fields[k]
                assert field.contents() == 0.0
                end = field.offset + len(field.raw_kv)
                assert header[end-4:end] == bytes(4)
                old[end-4:end] = struct.pack("<f", value)
            assert g.fields["dflash.selector_softcap_after_correction"].contents() is False
            source = R / "compact" / path.name
            with source.open("rb") as src:
                assert src.read(len(header)) == old
                assert hashlib.file_digest(src, "sha256").hexdigest() == pin["payload"]
            original = hashlib.sha256(old)
        h = hashlib.sha256(header)
        payload = hashlib.sha256()
        tensors = {}
        for t in g.tensors:
            assert f.tell() == t.data_offset
            shape = t.shape.tolist()
            while shape[-1] == 1:
                shape.pop()
            block = f.read(t.n_bytes)
            assert len(block) == t.n_bytes
            tensors[t.name] = (shape, t.tensor_type.name, digest(block))
            h.update(block)
            payload.update(block)
            if pin:
                original.update(block)
        assert not f.read(1)
        if pin:
            assert h.hexdigest() == pin["sha256"] and original.hexdigest() == pin["source"]
            assert payload.hexdigest() == pin["payload"]
        print(path.name, h.hexdigest(), len(tensors), "tensors")
        return fields, tensors

subprocess.run(["sha256sum", "-c", "runtime.sha256", "models.sha256"], cwd=I, check=True)
manifest = (RAW / "manifest.json").read_bytes()
assert digest(manifest) == "c2dab91f4d21df8beced6ccab46c88a8362942a7ce2995e9780b3d03b960990b"
data = {k: inspect(RAW / f"{k}.gguf", pin) for k, pin in json.loads(manifest).items()}
pilot = inspect(R.parents[0] / "glimmer-pilot/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf")
mf, mt = data["matched-Q4_K"]
qf, qt = data["w1a8-Q4_K"]
sf, st = data["w1a8-Q6_K"]
assert pilot[1] == mt and len(mt) == 81
assert mf == {k:v for k,v in qf.items() if not k.startswith("control.") and ".w1ax." not in k}
shared = set(mt) & set(qt)
assert len(shared) == 66 and all(mt[k] == qt[k] for k in shared)
assert set(qt) == set(st) and len(qt) == 121
changed = {k for k in qt if qt[k] != st[k]}
assert changed == {"fc.weight"} | {f"blk.{i}.attn_{p}.weight" for i in range(5) for p in ("q","k","v","output")}
assert all(qt[k][0] == st[k][0] and qt[k][1] == "Q4_K" and st[k][1] == "Q6_K" for k in changed)
print("Q6 fields differing", sorted(k for k in set(qf)|set(sf) if qf.get(k)!=sf.get(k)))
assert all(qf.get(k)==sf.get(k) for k in set(qf)|set(sf) if k.startswith("dflash."))
print("PINS_PASS 81 pilot tensors, 66 common tensors, 21 Q6 projections, two modified scores per source")
