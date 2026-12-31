from __future__ import annotations

import inspect
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import gguf
import numpy as np
import torch
from gguf.constants import GGMLQuantizationType

from bitdraft.io import Record, atomic_write_bytes, canonical_json, sha256_bytes
from bitdraft.model.export import write_gguf
from bitdraft.model.gguf_io import FastGGUFWriter
from bitdraft.model.w1m import Table
from bitdraft.model.weights import NativeArray
from bitdraft.train.dataset import Capture, Window

from .dflash2_model import (
    DFlash2Geometry,
    dflash2_shapes,
    is_dflash2_aux_frozen,
    is_dflash2_ffn,
    is_dflash2_quantized_table,
)
from .dflash2_trainer import SyntheticCorpus

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float32]]
ByteArray = np.ndarray[tuple[int, ...], np.dtype[np.uint8]]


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


@dataclass(frozen=True)
class TinyDFlash2Inputs:
    geometry: DFlash2Geometry
    vocab: int
    mask: int
    eog: int
    source: Path
    baseline: Path
    target_tables: Path
    quantizer: Path
    corpus: SyntheticCorpus
    alt_corpus: SyntheticCorpus


def write_dflash2_gguf(
    path: Path,
    geometry: DFlash2Geometry,
    tensors: dict[str, tuple[NativeArray, str]],
    mask: int,
    extra_meta: dict[str, object] | None = None,
) -> Path:
    kind_map: dict[str, GGMLQuantizationType] = {
        "F32": GGMLQuantizationType.F32,
        "F16": GGMLQuantizationType.F16,
        "BF16": GGMLQuantizationType.BF16,
        "I32": GGMLQuantizationType.I32,
        "Q4_K": GGMLQuantizationType.Q4_K,
        "Q6_K": GGMLQuantizationType.Q6_K,
    }
    writer = FastGGUFWriter(None, "dflash")
    meta: dict[str, object] = {
        "dflash.embedding_length": geometry.hidden,
        "dflash.feed_forward_length": geometry.intermediate,
        "dflash.attention.head_count": geometry.heads,
        "dflash.attention.head_count_kv": geometry.kv_heads,
        "dflash.attention.key_length": geometry.head_dim,
        "dflash.block_count": geometry.layers,
        "dflash.block_size": geometry.slots,
        "dflash.target_layers": list(geometry.target_layers),
        "dflash.attention.sliding_window": geometry.window,
        "dflash.attention.sliding_window_pattern": list(geometry.swa_pattern),
        "dflash.attention.layer_norm_rms_epsilon": geometry.epsilon,
        "dflash.rope.freq_base": geometry.theta,
        "dflash.logit_scale": geometry.logit_scale,
        "dflash.final_logit_softcapping": geometry.final_logit_softcapping,
        "dflash.component.tied": geometry.tie_word_embeddings,
        "tokenizer.ggml.mask_token_id": mask,
    }
    if geometry.has_conv:
        meta["dflash.conv_kernel_size"] = geometry.conv_kernel_size
        meta["dflash.conv_group_size"] = geometry.conv_group_size
    if geometry.has_selector:
        meta["dflash.selector_rank"] = geometry.selector_rank
        meta["dflash.selector_top_k"] = geometry.selector_top_k
        meta["dflash.selector_softcap_after_correction"] = (
            geometry.selector_softcap_after_correction
        )
    if extra_meta:
        meta.update(extra_meta)
    for key, val in meta.items():
        if isinstance(val, bool):
            writer.add_bool(key, val)
        elif isinstance(val, int):
            writer.add_uint32(key, val)
        elif isinstance(val, float):
            writer.add_float32(key, val)
        elif isinstance(val, str):
            writer.add_string(key, val)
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


def _make_synthetic_corpus(
    geometry: DFlash2Geometry,
    eog: int,
    seed: int,
    *,
    num_records: int = 3,
    seq_len: int = 28,
    slots: int = 4,
    piece_limit: int | None = None,
    fc_table: Table | None = None,
    fusion_sha: str | None = None,
) -> SyntheticCorpus:
    rng = np.random.default_rng(seed)
    items: list[tuple[Capture, tuple[Window, ...], int | None]] = []
    digest_rows: list[Record] = []
    for i in range(num_records):
        toks = tuple(int((i * 11 + s * 5 + 1) % (eog - 2)) + 1 for s in range(seq_len - 1)) + (eog,)
        raw_feats = (rng.standard_normal((seq_len, geometry.taps * geometry.hidden)) * 0.2).astype(
            np.float32
        )
        feat_tensor = torch.from_numpy(raw_feats)
        fused = fc_table is not None
        if fc_table is not None:
            with torch.no_grad():
                feat_tensor = fc_table.forward(feat_tensor).half()
        anchors = tuple(range(6, seq_len - slots, 3))
        windows = tuple(
            Window(anchor=a, labels=toks[a + 1 : a + slots])
            for a in anchors
            if a + slots <= seq_len
        )
        cap = Capture(
            record_id=f"synth-train-{seed}-{i}",
            tokens=toks,
            features=feat_tensor,
            windows=windows,
            fused=fused,
            fusion_sha256=fusion_sha if fused else None,
        )
        items.append((cap, windows, piece_limit))
        digest_rows.append(
            {
                "id": cap.record_id,
                "tokens": list(toks),
                "anchors": [w.anchor for w in windows],
                "fused": fused,
                "feat_sha": sha256_bytes(feat_tensor.numpy().tobytes()),
            }
        )
    dataset_sha = sha256_bytes(canonical_json({"seed": seed, "rows": digest_rows}))
    return SyntheticCorpus(
        dataset_sha256=dataset_sha,
        items=tuple(items),
        fused=fc_table is not None,
        fusion_sha256=fusion_sha if fc_table is not None else None,
        slots=slots,
        seed=seed,
    )


def make_tiny_dflash2_inputs(
    root: Path,
    *,
    geometry: DFlash2Geometry | None = None,
    vocab: int = 64,
    mask: int = 63,
    seed: int = 42,
    slots: int = 4,
) -> TinyDFlash2Inputs:
    cfg = DFlash2Geometry.tiny_synthetic() if geometry is None else geometry
    rng = np.random.default_rng(seed)
    eog = mask - 1
    expected = dflash2_shapes(cfg, vocab)

    src_t: dict[str, tuple[NativeArray, str]] = {}
    base_t: dict[str, tuple[NativeArray, str]] = {}

    for name, shape in expected.items():
        if len(shape) == 1:
            vec = (0.95 + rng.uniform(-0.08, 0.08, size=shape)).astype(np.float32)
            src_t[name] = base_t[name] = (vec, "F32")
            continue
        if name.endswith(("attn_conv_base", "ffn_conv_base")):
            # Identity-like tap-0 ~ 1.0, small tap-1 ~ 0.05 matching residual depthwise conv.
            arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
            arr[:, 0, :] += 1.0
            src_t[name] = base_t[name] = (arr, "F32")
            continue
        scale = 0.04 if is_dflash2_aux_frozen(name) else 0.08
        mat = (rng.standard_normal(shape) * scale).astype(np.float32)
        bf16 = cast(NativeArray, gguf.quantize(mat, GGMLQuantizationType.BF16))
        src_t[name] = (bf16, "BF16")
        if is_dflash2_ffn(name):
            dec = gguf.dequantize(bf16, GGMLQuantizationType.BF16).reshape(shape).astype(np.float32)
            qt = "Q6_K" if name.endswith("ffn_down.weight") else "Q4_K"
            base_t[name] = (encode_q6_k(dec) if qt == "Q6_K" else encode_q4_k(dec), qt)
        elif is_dflash2_quantized_table(name):
            qt = "Q6_K" if name.endswith("attn_v.weight") else "Q4_K"
            base_t[name] = (encode_q6_k(mat) if qt == "Q6_K" else encode_q4_k(mat), qt)
        elif is_dflash2_aux_frozen(name):
            # Official DFlash2 keeps conv_proj and selector tables in BF16.
            base_t[name] = (bf16, "BF16")
        else:
            raise ValueError("unhandled tensor in synthetic fixture: " + name)

    source = write_dflash2_gguf(root / "source.gguf", cfg, src_t, mask)
    baseline = write_dflash2_gguf(root / "baseline.gguf", cfg, base_t, mask)

    emb_mat = (rng.standard_normal((vocab, cfg.hidden)) * 0.1).astype(np.float32)
    out_mat = (
        emb_mat.copy()
        if cfg.tie_word_embeddings
        else (rng.standard_normal((vocab, cfg.hidden)) * 0.12).astype(np.float32)
    )
    target_tables = write_dflash2_gguf(
        root / "target_tables.gguf",
        cfg,
        {
            "token_embd.weight": (
                cast(NativeArray, gguf.quantize(emb_mat, GGMLQuantizationType.BF16)),
                "BF16",
            ),
            "output.weight": (
                cast(NativeArray, gguf.quantize(out_mat, GGMLQuantizationType.BF16)),
                "BF16",
            ),
        },
        mask,
    )

    quantizer = root / "quantize-table"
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

    corpus = _make_synthetic_corpus(cfg, eog, seed=seed + 100, slots=slots)
    alt_corpus = _make_synthetic_corpus(cfg, eog, seed=seed + 200, slots=slots)
    return TinyDFlash2Inputs(
        geometry=cfg,
        vocab=vocab,
        mask=mask,
        eog=eog,
        source=source,
        baseline=baseline,
        target_tables=target_tables,
        quantizer=quantizer,
        corpus=corpus,
        alt_corpus=alt_corpus,
    )
