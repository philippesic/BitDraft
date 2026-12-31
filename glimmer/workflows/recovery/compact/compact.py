import ctypes as c
import hashlib
import json
import os
import resource
import sys
from pathlib import Path

import numpy as np
from gguf import GGML_QUANT_SIZES
from gguf import GGMLQuantizationType as K
from gguf_io import FastGGUFWriter, WriterState, open_gguf

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "compression"
SRC = BASE / "w1a8-native.gguf"
LIB = HERE.parent / "native/build/bin/libggml-base.so"
TEST = HERE.parent / "native/tests/bin/test_dflash2_native"
Q4 = HERE.parents[1] / "glimmer-pilot/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
NV = (
    HERE.parents[1]
    / "glimmer-production/Muse-Glimmer-1.5-30B-NVFP4-assistant/model.safetensors"
)
PINS = {
    SRC: "37dbb5522c66388c371006d9f9292f8a5b3b0f2ff4aba263cc5a46a3e717ad01",
    Q4: "0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745",
    NV: "afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe",
}
TARGETS = {"fc.weight"} | {
    f"blk.{layer}.attn_{proj}.weight"
    for layer in range(5)
    for proj in ("q", "k", "v", "output")
}
CHUNK = 4 << 20
D, V = 6656, 202048
TABLES = {
    "token_embd.weight": BASE / "model.language_model.embed_tokens.bf16",
    "output.weight": BASE / "lm_head.bf16",
}


def guard():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))


def sha(path):
    with path.open("rb") as f:
        result = hashlib.file_digest(f, "sha256").hexdigest()
    assert path not in PINS or PINS[path] == result
    return result


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def chunks(f, offset, n, step=CHUNK):
    f.seek(offset)
    for start in range(0, n, step):
        size = min(step, n - start)
        block = f.read(size)
        assert len(block) == size
        yield block


def quantizer(kind):
    lib = c.CDLL(str(LIB))
    encode = lib.ggml_quantize_chunk
    encode.argtypes = [
        c.c_int,
        c.c_void_p,
        c.c_void_p,
        c.c_int64,
        c.c_int64,
        c.c_int64,
        c.c_void_p,
    ]
    encode.restype = c.c_size_t
    valid = lib.ggml_validate_row_data
    valid.argtypes = [c.c_int, c.c_void_p, c.c_size_t]
    valid.restype = c.c_bool
    decode = getattr(lib, "dequantize_row_" + kind.name.replace("Q", "q"))
    decode.argtypes = [c.c_void_p, c.c_void_p, c.c_int64]
    decode.restype = None
    return encode, valid, decode


def quantize(t, f, out, kind, fn):
    encode, valid, decode = fn
    k, m = map(int, t.shape)
    block, size = GGML_QUANT_SIZES[kind]
    assert t.tensor_type == K.BF16 and k % block == 0
    rows = CHUNK // (2 * k)
    total = ref = err = 0
    for buf in chunks(f, t.data_offset, t.n_bytes, rows * 2 * k):
        x = np.frombuffer(buf, dtype="<u2").astype("<u4")
        x <<= 16
        x = x.view("<f4")
        assert np.isfinite(x).all()
        code = np.empty(x.size // block * size, np.uint8)
        n = encode(kind, x.ctypes.data, code.ctypes.data, 0, x.size // k, k, None)
        assert n == code.size and valid(kind, code.ctypes.data, n)
        y = np.empty_like(x)
        decode(code.ctypes.data, y.ctypes.data, x.size)
        assert np.isfinite(y).all()
        y -= x
        ref += float(np.sum(x * x, dtype=np.float64))
        err += float(np.sum(y * y, dtype=np.float64))
        total += out.write(code)
    assert total == m * k // block * size
    return {
        "bytes": total,
        "relative_l2": (err / ref) ** 0.5,
        "squared_error": err,
        "squared_norm": ref,
    }


def declare(w, name, shape, kind):
    block, size = GGML_QUANT_SIZES[kind]
    assert shape[0] % block == 0
    storage = (*reversed(shape[1:]), int(shape[0]) // block * size)
    w.add_tensor(name, np.broadcast_to(np.uint8(0), storage), raw_dtype=kind)


def write(src, out, kind=None, private=False):
    w = FastGGUFWriter(None, "dflash")
    changes = {}
    with open_gguf(src) as r, src.open("rb") as f:
        assert (
            len(r.tensors) == 121
            and r.fields["dflash.w1ax.private_head"].contents() is False
        )
        w.copy_fields(r, skip=["general.architecture"])
        if kind:
            w.add_uint32("general.quantization_version", 2)
            fn = quantizer(kind)
        if private:
            w.add_bool("dflash.w1ax.private_head", True)
        for t in r.tensors:
            if kind and t.name in TARGETS:
                declare(w, t.name, t.shape.tolist(), kind)
            else:
                w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        if private:
            for name in TABLES:
                declare(w, name, (D, V), K.BF16)
        w.fout = [out]
        w.state = WriterState.EMPTY
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        w.write_padding(out, out.tell())
        for t in r.tensors:
            if kind and t.name in TARGETS:
                changes[t.name] = quantize(t, f, out, kind, fn)
                print(t.name, changes[t.name]["bytes"], flush=True)
            else:
                for b in chunks(f, t.data_offset, t.n_bytes):
                    out.write(b)
            w.write_padding(out, out.tell())
        if private:
            for path in TABLES.values():
                assert path.stat().st_size == 2 * D * V
                with path.open("rb") as table:
                    for b in chunks(table, 0, 2 * D * V):
                        out.write(b)
                w.write_padding(out, out.tell())
        out.flush()
    return changes


if __name__ == "__main__":
    guard()
    kind = K[sys.argv[1]]
    assert kind in {K.Q4_K, K.Q6_K}
    dst = Path(sys.argv[2]) / ("w1a8-" + kind.name + ".gguf")
    assert dst.resolve().is_relative_to(HERE)
    src_digest = sha(SRC)
    with dst.open("xb") as out:
        changes = write(SRC, out, kind)
    assert set(changes) == TARGETS
    rec = {
        "source": src_digest,
        "sha256": sha(dst),
        "library": sha(LIB),
        "bytes": dst.stat().st_size,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    print(rec)
    save(dst.with_suffix(".json"), {**rec, "converted": changes})
