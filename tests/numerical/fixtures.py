import inspect
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import gguf
import numpy as np
import torch

from bitdraft.io import (
    Record,
    atomic_write_bytes,
    canonical_json,
    file_ref,
    sha256_bytes,
    write_json,
)
from bitdraft.model.export import write_gguf
from bitdraft.model.w1m import Geometry
from bitdraft.model.weights import TAPS, NativeArray, gguf_api, is_ffn, is_table, shapes
from bitdraft.train.dataset import TAP_SEMANTICS

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float32]]
ByteArray = np.ndarray[tuple[int, ...], np.dtype[np.uint8]]


@dataclass(frozen=True)
class TinyInputs:
    geometry: Geometry
    vocab: int
    mask: int
    eog: int
    source: Path
    baseline: Path
    vocabulary: Path
    corpus: Path
    dev_corpus: Path
    quantizer: Path


def tiny_geometry(
    layers: int = 2,
    hidden: int = 256,
    intermediate: int = 256,
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 64,
    slots: int = 16,
    window: int = 32,
) -> Geometry:
    return Geometry(
        hidden=hidden,
        intermediate=intermediate,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        layers=layers,
        slots=slots,
        taps=len(TAPS),
        window=window,
    )


def encode_q4_k(matrix: FloatArray) -> ByteArray:
    rows, cols = int(matrix.shape[0]), int(matrix.shape[1])
    x = np.ascontiguousarray(matrix, dtype=np.float32).reshape(-1, 8, 32)
    nb = x.shape[0]
    low = np.minimum(x.min(axis=-1), np.float32(0.0))
    sub_s, sub_m = np.maximum(x.max(axis=-1) - low, np.float32(0.0)) / np.float32(15.0), -low
    d_f16 = (sub_s.max(axis=-1, keepdims=True) / np.float32(63.0)).astype(np.float16)
    dm_f16 = (sub_m.max(axis=-1, keepdims=True) / np.float32(63.0)).astype(np.float16)
    dv, dmv = d_f16.astype(np.float32), dm_f16.astype(np.float32)
    sc = (
        np.where(dv > 0, np.rint(sub_s / np.where(dv > 0, dv, 1.0)), 0).clip(0, 63).astype(np.uint8)
    )
    mn = (
        np.where(dmv > 0, np.rint(sub_m / np.where(dmv > 0, dmv, 1.0)), 0)
        .clip(0, 63)
        .astype(np.uint8)
    )
    scales = np.zeros((nb, 12), dtype=np.uint8)
    scales[:, 0:4] = (sc[:, 0:4] & 0x3F) | ((sc[:, 4:8] & 0x30) << 2)
    scales[:, 4:8] = (mn[:, 0:4] & 0x3F) | ((mn[:, 4:8] & 0x30) << 2)
    scales[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    ed, edm = (dv * sc.astype(np.float32))[:, :, None], (dmv * mn.astype(np.float32))[:, :, None]
    q = (
        np.where(ed > 0, np.rint((x + edm) / np.where(ed > 0, ed, np.float32(1.0))), 0)
        .clip(0, 15)
        .astype(np.uint8)
    )
    qp = q.reshape(nb, 4, 2, 32)
    qs = (qp[:, :, 0, :] | (qp[:, :, 1, :] << np.uint8(4))).reshape(nb, 128)
    return cast(
        ByteArray,
        np.ascontiguousarray(
            np.concatenate(
                [d_f16.view(np.uint8), dm_f16.view(np.uint8), scales, qs], axis=1
            ).reshape(rows, (cols // 256) * 144)
        ),
    )


def encode_q6_k(matrix: FloatArray) -> ByteArray:
    rows, cols = int(matrix.shape[0]), int(matrix.shape[1])
    x = np.ascontiguousarray(matrix, dtype=np.float32).reshape(-1, 16, 16)
    nb = x.shape[0]
    sub_s = np.abs(x).max(axis=-1) / np.float32(31.0)
    d_f16 = (sub_s.max(axis=-1, keepdims=True) / np.float32(127.0)).astype(np.float16)
    dv = d_f16.astype(np.float32)
    sc = (
        np.where(dv > 0, np.rint(sub_s / np.where(dv > 0, dv, 1.0)), 0)
        .clip(-127, 127)
        .astype(np.int8)
    )
    ed = (dv * sc.astype(np.float32))[:, :, None]
    q = (
        np.where(ed > 0, np.rint(x / np.where(ed > 0, ed, np.float32(1.0))), 0).clip(-32, 31) + 32
    ).astype(np.uint8)
    q8 = q.reshape(nb, 2, 4, 32)
    ql = np.concatenate(
        [
            (q8[:, :, 0, :] & 0x0F) | ((q8[:, :, 2, :] & 0x0F) << np.uint8(4)),
            (q8[:, :, 1, :] & 0x0F) | ((q8[:, :, 3, :] & 0x0F) << np.uint8(4)),
        ],
        axis=2,
    ).reshape(nb, 128)
    qh = (
        ((q8[:, :, 0, :] >> np.uint8(4)) & 0x03)
        | (((q8[:, :, 1, :] >> np.uint8(4)) & 0x03) << np.uint8(2))
        | (((q8[:, :, 2, :] >> np.uint8(4)) & 0x03) << np.uint8(4))
        | (((q8[:, :, 3, :] >> np.uint8(4)) & 0x03) << np.uint8(6))
    ).reshape(nb, 64)
    return cast(
        ByteArray,
        np.ascontiguousarray(
            np.concatenate([ql, qh, sc.view(np.uint8), d_f16.view(np.uint8)], axis=1).reshape(
                rows, (cols // 256) * 210
            )
        ),
    )


def write_tiny_gguf(
    path: Path,
    geometry: Geometry,
    tensors: dict[str, tuple[NativeArray, str]],
    mask: int,
    extra_meta: dict[str, object] | None = None,
) -> Path:
    kinds = gguf.GGMLQuantizationType
    kind_map: dict[str, object] = {
        "F32": kinds.F32,
        "BF16": kinds.BF16,
        "Q4_K": kinds.Q4_K,
        "Q6_K": kinds.Q6_K,
    }
    writer = gguf_api().GGUFWriter(None, "dflash")
    meta: dict[str, object] = {
        "dflash.embedding_length": geometry.hidden,
        "dflash.feed_forward_length": geometry.intermediate,
        "dflash.attention.head_count": geometry.heads,
        "dflash.attention.head_count_kv": geometry.kv_heads,
        "dflash.attention.key_length": geometry.head_dim,
        "dflash.block_count": geometry.layers,
        "dflash.block_size": geometry.slots,
        "dflash.target_layers": list(TAPS),
        "dflash.attention.sliding_window": geometry.window,
        "dflash.attention.layer_norm_rms_epsilon": geometry.epsilon,
        "dflash.rope.freq_base": geometry.theta,
        "tokenizer.ggml.mask_token_id": mask,
    }
    if extra_meta:
        meta.update(extra_meta)
    for key, val in meta.items():
        if isinstance(val, int):
            writer.add_uint32(key, val)
        elif isinstance(val, float):
            writer.add_float32(key, val)
        elif isinstance(val, list):
            writer.add_array(key, val)
    buffers: list[ByteArray] = []
    for name, (array, kind) in tensors.items():
        cont = cast(NativeArray, np.ascontiguousarray(array))
        writer.add_tensor(name, cont, raw_dtype=kind_map[kind])
        buffers.append(cast(ByteArray, cont.view(np.uint8).reshape(-1)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as sink:
        write_gguf(writer, sink, buffers)
    return path


def _write_record(
    cell: Path,
    rec_id: str,
    role: str,
    tokens: list[int],
    eog: int,
    hidden: int,
    target_sha: str,
    rng: np.random.Generator,
    feature_dtype: str = "float32",
) -> Record:
    cell.mkdir(parents=True, exist_ok=True)
    is_half = feature_dtype == "float16"
    files: list[Record] = []
    for tap in TAPS:
        arr = (rng.standard_normal((len(tokens), hidden)) * 0.2).astype(
            np.float16 if is_half else np.float32
        )
        fpath = cell / f"layer-{tap}.{'f16' if is_half else 'f32'}"
        atomic_write_bytes(fpath, arr.tobytes())
        files.append(file_ref(fpath))
    meta_path = cell / "training-metadata.json"
    atomic_write_bytes(
        meta_path,
        canonical_json(
            {
                "input_tokens": tokens,
                "prompt_tokens": 5,
                "logit_positions": list(range(4, len(tokens) - 1)),
                "greedy_ids": tokens[5:],
                "eog_ids": [eog],
                "taps": list(TAPS),
                "feature_semantics": TAP_SEMANTICS,
                "feature_dtype": feature_dtype,
                "window_policy": "full15",
                "target_sha256": target_sha,
            }
        ),
    )
    return {
        "id": rec_id,
        "source": "synthetic",
        "group": f"grp-{rec_id}",
        "topic": "code",
        "aliases": [],
        "role": role,
        "ancestry": "verified",
        "prior_use": "unknown",
        "metadata": file_ref(meta_path),
        "files": files,
    }


def make_tiny_inputs(
    tmp: Path,
    geometry: Geometry | None = None,
    vocab: int = 64,
    mask: int = 63,
    seed: int = 42,
    feature_dtype: str = "float32",
    records: int = 2,
) -> TinyInputs:
    geom = tiny_geometry() if geometry is None else geometry
    rng = np.random.default_rng(seed)
    eog = mask - 1
    src_t: dict[str, tuple[NativeArray, str]] = {}
    base_t: dict[str, tuple[NativeArray, str]] = {}
    for name, shape in shapes(geom).items():
        if len(shape) == 1:
            vec = (0.9 + rng.uniform(-0.1, 0.1, size=shape)).astype(np.float32)
            src_t[name] = base_t[name] = (vec, "F32")
            continue
        mat = (rng.standard_normal(shape) * 0.08).astype(np.float32)
        bf16 = gguf.quantize(mat, gguf.GGMLQuantizationType.BF16)
        src_t[name] = (bf16, "BF16")
        if is_ffn(name):
            dec = (
                gguf.dequantize(bf16, gguf.GGMLQuantizationType.BF16)
                .reshape(shape)
                .astype(np.float32)
            )
            qt = "Q6_K" if name.endswith("ffn_down.weight") else "Q4_K"
            base_t[name] = (encode_q6_k(dec) if qt == "Q6_K" else encode_q4_k(dec), qt)
        elif is_table(name):
            qt = "Q6_K" if name.endswith("attn_v.weight") else "Q4_K"
            base_t[name] = (encode_q6_k(mat) if qt == "Q6_K" else encode_q4_k(mat), qt)
    source = write_tiny_gguf(tmp / "source.gguf", geom, src_t, mask)
    baseline = write_tiny_gguf(tmp / "baseline.gguf", geom, base_t, mask)
    vocab_p = write_tiny_gguf(
        tmp / "vocab.gguf",
        geom,
        {
            "token_embd.weight": (
                encode_q4_k((rng.standard_normal((vocab, geom.hidden)) * 0.1).astype(np.float32)),
                "Q4_K",
            )
        },
        mask,
    )
    target_sha = sha256_bytes(b"synthetic-target-v1")
    rows = [
        _write_record(
            tmp / "corpus" / f"train-{i}",
            f"train-{i}",
            "train",
            [int((i * 7 + s * 3) % (eog - 2)) + 1 for s in range(25)] + [eog],
            eog,
            geom.hidden,
            target_sha,
            rng,
            feature_dtype,
        )
        for i in range(records)
    ]
    corpus = write_json(
        tmp / "corpus" / "corpus.json",
        {
            "schema": 1,
            "target_sha256": target_sha,
            "protected": ["heldout24"],
            "expected_train": records,
            "records": rows,
        },
    )
    dev_row = _write_record(
        tmp / "dev" / "dev-0",
        "dev-0",
        "dev",
        [int((s * 5 + 2) % (eog - 2)) + 1 for s in range(24)] + [eog],
        eog,
        geom.hidden,
        target_sha,
        rng,
        feature_dtype,
    )
    dev_corpus = write_json(
        tmp / "dev" / "corpus.json",
        {
            "schema": 1,
            "target_sha256": target_sha,
            "protected": ["heldout24"],
            "expected_train": 0,
            "records": [dev_row],
        },
    )
    quantizer = tmp / "quantize-table"
    atomic_write_bytes(
        quantizer,
        (
            f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\nfrom typing import cast\nimport numpy as np\n"
            "FloatArray = np.ndarray\nByteArray = np.ndarray\n"
            + inspect.getsource(encode_q4_k)
            + "\n"
            + inspect.getsource(encode_q6_k)
            + "\n"
            "_, _, qtype, r, c, sp, dp = sys.argv\n"
            "m = np.fromfile(sp, dtype=np.float32).reshape(int(r), int(c))\n"
            "Path(dp).write_bytes((encode_q4_k(m) if qtype == 'Q4_K' else encode_q6_k(m)).tobytes())\n"
        ).encode("utf-8"),
    )
    os.chmod(quantizer, 0o755)
    return TinyInputs(
        geom, vocab, mask, eog, source, baseline, vocab_p, corpus, dev_corpus, quantizer
    )


def build_tiny_w1m(
    geometry: Geometry, vocab: int = 32, seed: int = 7
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    tensors = {
        name: torch.ones(shape, dtype=torch.float32)
        if len(shape) == 1
        else torch.randn(shape, generator=gen, dtype=torch.float32) * 0.08
        for name, shape in shapes(geometry).items()
    }
    return tensors, torch.randn((vocab, geometry.hidden), generator=gen, dtype=torch.float32) * 0.1
