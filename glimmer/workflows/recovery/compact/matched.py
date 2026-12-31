import hashlib
import json
import resource
import sys
from pathlib import Path

from compact import (
    HERE,
    Q4,
    FastGGUFWriter,
    WriterState,
    chunks,
    declare,
    guard,
    open_gguf,
    save,
    sha,
)


def inventory(path):
    with open_gguf(path) as r, path.open("rb") as f:
        keys = {
            k: hashlib.sha256(v.raw_kv).hexdigest()
            for k, v in r.fields.items()
            if not k.startswith("GGUF.")
        }
        tensors = {}
        for t in r.tensors:
            shape = t.shape.tolist()
            while shape[-1] == 1:
                shape.pop()
            h = hashlib.sha256()
            for b in chunks(f, t.data_offset, t.n_bytes):
                h.update(b)
            tensors[t.name] = (shape, t.tensor_type, h.hexdigest())
        return keys, tensors


def build(out):
    ref = out / "w1a8-Q4_K.gguf"
    dst = out / "matched-Q4_K.gguf"
    audit = json.loads((out / "audit.json").read_text())
    assert sha(Q4) == audit["pilot"]["sha256"] and sha(ref) == audit["Q4_K"]["sha256"]
    w = FastGGUFWriter(None, "dflash")
    with open_gguf(ref) as r:
        keep = {
            k
            for k in r.fields
            if not (k.startswith(("GGUF.", "control.")) or ".w1ax." in k)
        }
        w.copy_fields(r, skip=set(r.fields) - keep)
    with open_gguf(Q4) as r, Q4.open("rb") as f, dst.open("xb") as out_file:
        for t in r.tensors:
            shape = t.shape.tolist()
            while shape[-1] == 1:
                shape.pop()
            declare(w, t.name, shape, t.tensor_type)
        w.fout = [out_file]
        w.state = WriterState.EMPTY
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        w.write_padding(out_file, out_file.tell())
        for t in r.tensors:
            for b in chunks(f, t.data_offset, t.n_bytes):
                out_file.write(b)
            w.write_padding(out_file, out_file.tell())


def verify(out):
    ref = out / "w1a8-Q4_K.gguf"
    dst = out / "matched-Q4_K.gguf"
    audit = json.loads((out / "audit.json").read_text())
    assert sha(Q4) == audit["pilot"]["sha256"] and sha(ref) == audit["Q4_K"]["sha256"]
    with open_gguf(dst) as r:
        header = r.data_offset
    keys, tensors = inventory(dst)
    base, compact = inventory(ref)
    keep = {k for k in base if not (k.startswith("control.") or ".w1ax." in k)}
    _, pilot = inventory(Q4)
    assert {k: base[k] for k in keep} == keys
    assert tensors == pilot and len(tensors) == 81
    common = set(tensors) & set(compact)
    assert len(common) == 66 and all(tensors[k] == compact[k] for k in common)
    assert len([k for k in tensors if tensors[k][1].name == "Q4_K"]) == 36
    comp = dict(audit["pilot"]["components"], overhead=header)
    assert sum(comp.values()) == dst.stat().st_size
    rec = {
        "file_bytes": dst.stat().st_size,
        "sha256": sha(dst),
        "components": comp,
        "matched_fields": len(keys),
        "identical_to_pilot": len(tensors),
        "identical_to_compact": len(common),
        "savings": {
            k: 1 - audit[k]["file_bytes"] / dst.stat().st_size for k in ("Q4_K", "Q6_K")
        },
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    save(dst.with_suffix(".json"), rec)
    print(rec)


if __name__ == "__main__":
    guard()
    out = Path(sys.argv[1])
    assert out.resolve().is_relative_to(HERE)
    if "--verify-only" not in sys.argv:
        build(out)
    verify(out)
