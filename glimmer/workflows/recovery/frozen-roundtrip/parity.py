import ast
import ctypes as ct
import math
import struct

import arithmetic as cpu
import head
import numpy as np
import torch
from common import GGUF, INPUT, INPUT_SHA, OUT, SOURCE, SOURCE_SHA, TABLES, R, check, finish, read
from torch.nn import functional as F
from trainer import dflash2_gguf as gg
from trainer.dflash2_model import dflash2_conv

from bitdraft.model.gguf_io import open_gguf
from bitdraft.model.w1m import Projection

D, V, MASK = 6656, 202048, 201818
q4 = ct.CDLL(str(OUT / "q4.so")).q4_linear
q4.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3 + [ct.c_char_p]
q4.restype = ct.c_int


def body(env):
    path = R / "parity-trace/replay.py"
    check(path, "a00a641f1ed78a4310a07e3e1cdbd8c641580010d9a5adc77d4517ddb7f9db6d")
    parsed = ast.parse(path.read_text())
    names = {"norm", "conv", "pack", "binary", "layer", "body"}
    parsed.body = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(parsed.body) == len(names)
    exec(compile(parsed, str(path), "exec"), env)
    return env["body"]()


def table(name):
    path = R / "compression" / (name + ".bf16")
    return torch.from_file(str(path), size=V * D, dtype=torch.bfloat16).view(V, D)


@torch.no_grad()
def predict(path, pin):
    check(path, pin)
    with INPUT.open("rb") as f:
        assert struct.unpack("<Iiiii", f.read(20)) == (0x49324644, 8, 5 * D, 1, 16)
        features = torch.from_numpy(np.fromfile(f, "<f4", 8 * 5 * D).reshape(8, 5 * D))
        assert struct.unpack("<8i", f.read(32)) == tuple(range(8))
        tokens = list(struct.unpack("<16i", f.read(64)))
        assert tokens[1:] == [MASK] * 15
    counts = {}
    cpu.calls = 0
    with open_gguf(path) as reader:
        records = gg._tensor_map(reader, "q4")
        cfg, mask = gg._geometry_from_reader(reader)
        assert cfg.logit_scale == cfg.final_logit_softcapping == 0 and mask == MASK

        def weight(name, raw=False):
            item = records[name]
            shape = tuple(map(int, item.shape[::-1]))
            if item.tensor_type.name == "BF16":
                offset = item.data_offset // 2
                data = torch.from_file(
                    str(path), size=offset + item.n_elements, dtype=torch.bfloat16
                )
                w = data[offset:].view(shape)
                return w if raw else w.float()
            assert item.tensor_type.name == "F32" and not raw
            return gg._decode_any_tensor(item, shape)

        def dense(key, a, i, name):
            item = records[name]
            if item.tensor_type.name == "BF16":
                return cpu.linear(a, weight(name, raw=True))
            assert item.tensor_type.name == "Q4_K"
            cols, rows = map(int, item.shape)
            assert a.size(1) == cols and len(a) in (8, 16) and item.data.flags.c_contiguous
            assert item.data.nbytes == rows * (cols // 256) * 144
            counts[name] = counts.get(name, 0) + 1
            x = a.contiguous()
            out = torch.empty(len(a), rows)
            assert (
                q4(
                    item.data.ctypes.data,
                    cpu.ptr(x),
                    cpu.ptr(out),
                    rows,
                    cols,
                    len(a),
                    name.encode(),
                )
                == 0
            )
            return out

        env = dict(
            features=features,
            tokens=tokens,
            reader=reader,
            records=records,
            weight=weight,
            dense=dense,
            cfg=cfg,
            D=D,
            TABLES=list(TABLES),
            table=table,
            compare=lambda key, value, i: value,
            trace=False,
            local=False,
            match=True,
            mode="cpu",
            cpu=cpu,
            math=math,
            torch=torch,
            F=F,
            np=np,
            dflash2_conv=dflash2_conv,
            Projection=Projection,
        )
        hidden = body(env)
        assert len(counts) == 21 and sum(counts.values()) == 31 and cpu.calls == 10
        lm = table("lm_head")
        logits = torch.cat([cpu.linear(hidden, block) for block in lm.split(2048)], -1)
        lattice = head.selector(hidden, logits, tokens[0], weight, True)
        draft = head.walk(lattice)
        assert all(torch.isfinite(x).all() for x in (hidden, logits, lattice))
        print("prediction", path.name, draft.tolist())
        return hidden, logits, lattice, draft


def verify(prediction, path, pin):
    h, l, s, d = prediction
    check(path, pin)
    with path.open("rb") as f:
        assert struct.unpack("<Iiiii", f.read(20)) == (0x4F324644, 16, D, V, 1)
        actual = [torch.from_numpy(np.fromfile(f, "<f4", 16 * w).reshape(16, w)) for w in (D, V, D)]
        assert not f.read(1)
    result = dict(
        draft=d.tolist(),
        draft_matches=int((d == head.walk(actual[2])).sum()),
        q4_calls=31,
        bf16_body_calls=10,
    )
    for name, x, y in zip(("hidden", "logits"), (h, l), actual[:2], strict=True):
        result[name] = dict(
            mismatches=int((x != y).sum()), numel=x.numel(), max_abs=float((x - y).abs().max())
        )
    print("comparison", result)
    aligned = head.align(s, actual[2])
    assert torch.equal(head.walk(aligned), d)
    result["candidate_mismatches"] = int((aligned[1:, :16] != actual[2][1:, :16]).sum())
    result["transition_mismatches"] = int((aligned[1:, 16:272] != actual[2][1:, 16:272]).sum())
    assert (
        torch.equal(aligned, actual[2]) and torch.equal(h, actual[0]) and torch.equal(l, actual[1])
    )
    assert result["draft_matches"] == 15
    return result


if __name__ == "__main__":
    check(INPUT, INPUT_SHA)
    for name, pin in TABLES.items():
        check(R / "compression" / (name + ".bf16"), pin)
    exported = read("export")
    before = predict(SOURCE, SOURCE_SHA)
    after = predict(GGUF, exported["gguf"])
    native = read("native")
    assert native["gguf"] == exported["gguf"]
    finish(
        source=verify(before, R / "raw-head/v1/native-raw.bin", native["original"]),
        updated=verify(after, OUT / "native.bin", native["output"]),
        gguf=native["gguf"],
    )
