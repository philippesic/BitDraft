import json
from pathlib import Path

import numpy as np
import torch
from common import OUT, SOURCE, SOURCE_SHA, TABLES, check, identity, read
from export import operands
from trainer.dflash2_gguf import stream_dflash2_gguf

from bitdraft.model.export import ExportTensor
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf

assert __debug__
dst = Path(__file__).resolve().parent / "synthetic-step1.gguf"
assert not dst.exists()
check(OUT / "reference.json", "8673a07333a352230345fc85b6af131bda0a5301d9c16c0042eda9c75a8c26d1")
ref = read("reference")
path = OUT / "step1.pt"
ckpt = check(path, ref["checkpoint"])
check(SOURCE, SOURCE_SHA)
assert ref["inputs"]["source"] == SOURCE_SHA
assert ref["inputs"]["target_tables"] == identity(TABLES)
state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
assert state["schema"] == "dflash2-checkpoint-v1" and state["resume_inputs"] == ref["inputs"]
assert state["recipe"] == ref["recipe"] and state["geometry"] == ref["geometry"]
assert state["updates"] == state["optimizer_age"] == state["cursor"] == 1
assert state["gate_up_bits"] == 8 and state["plain"] is False
data, clips = operands(state["model"])
extra = {
    "control.frozen": "Q4_K attention and fusion, BF16/F32 auxiliaries, packed fixed signs",
    "control.source_gguf_sha256": SOURCE_SHA,
    "control.checkpoint_sha256": ckpt,
    "control.dataset_sha256": ref["inputs"]["dataset"],
    "control.tables_sha256": identity(TABLES),
    "control.training": "synthetic-only-frozen-sign-v1",
    "dflash.w1ax.config_hash": identity(
        [ref["inputs"], ref["recipe"], ref["signs"], "frozen-sign-v1"]
    ),
}
with open_gguf(SOURCE) as r:
    writer = FastGGUFWriter(None, "dflash")
    writer.copy_fields(r, skip=["general.architecture", *clips, *extra])
    for k, v in clips.items():
        writer.add_float32(k, v)
    for k, v in extra.items():
        writer.add_string(k, v)
    tensors = [
        ExportTensor(t.name, data.get(t.name, t.data), t.tensor_type, t.tensor_type.name)
        for t in r.tensors
    ]
    stream_dflash2_gguf(dst, writer, tensors)
    with open_gguf(dst) as out:
        assert all(out.fields[k].contents() == v for k, v in {**clips, **extra}.items())
        changed = []
        for a, b in zip(r.tensors, out.tensors, strict=True):
            assert a.name == b.name and a.tensor_type == b.tensor_type
            assert np.array_equal(a.shape, b.shape)
            assert np.array_equal(data.get(a.name, a.data), b.data)
            if not np.array_equal(a.data, b.data):
                changed.append(a.name)
        assert set(changed) <= data.keys() and changed
        n = sum(r.fields[k].contents() != v for k, v in clips.items())
print(
    json.dumps(
        dict(
            metadata=extra,
            changed=changed,
            clips_changed=n,
            gguf=check(dst),
            checkpoint=check(path, ckpt),
            size=dst.stat().st_size,
        ),
        indent=2,
    )
)
