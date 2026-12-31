import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Kind

from artifacts.recovery.compression.assets import OUT, TABLES, D, V
from bitdraft.io import sha256_file
from bitdraft.model.export import write_gguf
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf

base = Path(__file__).resolve().parent
tag = sys.argv[1]
path = OUT / (tag + "-native.gguf")
assert sha256_file(path) == json.loads((OUT / "audit.json").read_text())[tag]["sha256"]
receipt = json.loads((OUT / "assets.json").read_text())
sink = tempfile.TemporaryFile(dir=base, buffering=0)
files = []
with open_gguf(path) as source:
    w = FastGGUFWriter(None, "dflash")
    w.copy_fields(source, skip=["general.architecture", "dflash.w1ax.private_head"])
    w.add_bool("dflash.w1ax.private_head", True)
    for t in source.tensors:
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        files.append((path, t.data_offset, t.n_bytes))
    for name, key in zip(("token_embd.weight", "output.weight"), TABLES, strict=True):
        item = OUT / (key + ".bf16")
        assert item.stat().st_size == V * D * 2 and sha256_file(item) == receipt[key]["sha256"]
        data = np.memmap(item, mode="r", dtype=np.uint8, shape=(V, D * 2))
        w.add_tensor(name, data, raw_dtype=Kind.BF16)
        files.append((item, 0, item.stat().st_size))
    write_gguf(w, sink, [])
    for item, offset, size in files:
        with item.open("rb") as f:
            f.seek(offset)
            remain = size
            while remain:
                n = sink.write(f.read(min(4 << 20, remain)))
                assert n
                remain -= n
        w.write_padding(sink, size)
os.set_inheritable(sink.fileno(), True)
os.execl(
    base / "trace",
    "trace",
    "--run-parity",
    f"/proc/self/fd/{sink.fileno()}",
    "none",
    OUT / "native-input.bin",
    "out.bin",
    "--ngl",
    "0",
    "--fa",
    "off",
)
