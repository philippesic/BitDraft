import json
import os
import resource
import struct
import subprocess
import sys
import tempfile

import gguf
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as Kind

from artifacts.recovery.trainer.dflash2_gguf import stream_dflash2_gguf
from artifacts.recovery.trainer.dflash2_model import greedy_walk_lattice
from bitdraft.io import sha256_file
from bitdraft.model.export import ExportTensor, write_gguf
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf

from .assets import MASK, OUT, D, V, tables
from .control import sample

NATIVE = OUT.parent / "native/tests/bin/test_dflash2_native"
TARGET = OUT.parent / "local-nvfp4/models/Muse-Glimmer-1.5-30B-NVFP4.gguf"


def package(tag):
    dst = OUT / (tag + "-native.gguf")
    with open_gguf(OUT / (tag + ".gguf")) as source, open_gguf(TARGET) as target:
        w = FastGGUFWriter(None, "dflash")
        w.copy_fields(source, skip=["general.architecture"])
        w.add_uint32("dflash.attention.value_length", 128)
        for k, v in target.fields.items():
            if k.startswith("tokenizer.") and k not in source.fields:
                w.add_raw_field(k, bytes(v.raw_kv))
        tensors = [
            ExportTensor(t.name, gguf.dequantize(t.data, t.tensor_type), Kind.F32, "F32")
            if t.name.endswith("_conv_base")
            else ExportTensor(t.name, t.data, t.tensor_type, t.tensor_type.name)
            for t in source.tensors
        ]
        stream_dflash2_gguf(dst, w, tensors)
    return dst


def standalone(path, sink, widen):
    with open_gguf(path) as source:
        w = FastGGUFWriter(None, "dflash")
        w.copy_fields(source, skip=["general.architecture", "dflash.w1ax.private_head"])
        w.add_bool("dflash.w1ax.private_head", True)
        buffers = []
        for t in source.tensors:
            if widen and t.tensor_type == Kind.BF16:
                data = gguf.dequantize(t.data, t.tensor_type)
                w.add_tensor(t.name, data, raw_dtype=Kind.F32)
            else:
                data = t.data
                w.add_tensor(t.name, data, raw_dtype=t.tensor_type)
            buffers.append(data)
        for name, tensor in zip(("token_embd.weight", "output.weight"), tables(), strict=True):
            a = tensor.view(torch.uint8).numpy()
            w.add_tensor(name, a, raw_dtype=Kind.BF16)
            buffers.append(a)
        write_gguf(w, sink, buffers)
        sink.flush()


def parity(tag, widen=False):
    torch.set_num_threads(4)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    path = OUT / (tag + "-native.gguf") if widen else package(tag)
    label = tag + "-wide" if widen else tag
    rec = dict(path=str(path), bytes=path.stat().st_size, sha256=sha256_file(path))
    print(rec, flush=True)
    subprocess.run([NATIVE, "--check-load", path, "--ngl", "0"], check=True)
    seq = sample(20261231)
    length = seq.anchors[0]
    inp = OUT / "native-input.bin"
    output = OUT / (label + "-output.bin")
    with inp.open("wb") as f:
        f.write(struct.pack("<Iiiii", 0x49324644, length, 5 * D, 1, 16))
        seq.features[:length].numpy().tofile(f)
        f.write(struct.pack("<8i", *range(length)))
        f.write(struct.pack("<16i", seq.tokens[length], *([MASK] * 15)))
        f.write(struct.pack("<16i", *range(length, length + 16)))
    with tempfile.TemporaryFile(dir=OUT) as fd:
        standalone(path, fd, widen)
        rec["standalone_f32_body"] = widen
        subprocess.run(
            [
                NATIVE,
                "--run-parity",
                f"/proc/self/fd/{fd.fileno()}",
                "none",
                inp,
                output,
                "--ngl",
                "0",
                "--fa",
                "off",
            ],
            pass_fds=(fd.fileno(),),
            check=True,
        )
    ref = torch.load(OUT / (tag + ".pt"), weights_only=True)
    with output.open("rb") as f:
        assert struct.unpack("<Iiiii", f.read(20)) == (0x4F324644, 16, D, V, 1)
        for k, n in [("hidden", D), ("logits", V), ("selector", D)]:
            a = torch.frombuffer(bytearray(f.read(16 * n * 4)), dtype=torch.float32).view(16, n)
            assert torch.isfinite(a).all()
            if k == "selector":
                ids = a[:, :16].long()[None]
                scores = a[:, 16:272].reshape(1, 16, 16, 16)
                draft = torch.tensor(greedy_walk_lattice(ids, scores))[0]
                rec["draft"] = draft.tolist()
                rec["draft_matches_of_15"] = int((draft == ref["draft"][0]).sum())
            else:
                b = ref[k][0]
                rec[k] = dict(
                    max_abs=float((a - b).abs().max()),
                    mean_cosine=float(F.cosine_similarity(a, b).mean()),
                    relative_l2=float((a - b).norm() / b.norm()),
                )
        assert not f.read(1)
    rec["native_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    print(rec)
    (OUT / (label + "-native.json")).write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    parity(sys.argv[1], "--wide" in sys.argv)
