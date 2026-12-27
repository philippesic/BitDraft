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
    target_sha256: str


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
    n_blocks = x.shape[0]
    low = np.minimum(x.min(axis=-1), np.float32(0.0))
    span = np.maximum(x.max(axis=-1) - low, np.float32(0.0))
    sub_scale = span / np.float32(15.0)
    sub_min = -low
    d_f16 = (sub_scale.max(axis=-1, keepdims=True) / np.float32(63.0)).astype(np.float16)
    dm_f16 = (sub_min.max(axis=-1, keepdims=True) / np.float32(63.0)).astype(np.float16)
    d_val = d_f16.astype(np.float32)
    dm_val = dm_f16.astype(np.float32)
    sc = np.where(d_val > 0, np.rint(sub_scale / np.where(d_val > 0, d_val, 1.0)), 0).clip(0, 63)
    mn = np.where(dm_val > 0, np.rint(sub_min / np.where(dm_val > 0, dm_val, 1.0)), 0).clip(0, 63)
    sc_u8 = sc.astype(np.uint8)
    mn_u8 = mn.astype(np.uint8)
    scales = np.zeros((n_blocks, 12), dtype=np.uint8)
    scales[:, 0:4] = (sc_u8[:, 0:4] & 0x3F) | ((sc_u8[:, 4:8] & 0x30) << 2)
    scales[:, 4:8] = (mn_u8[:, 0:4] & 0x3F) | ((mn_u8[:, 4:8] & 0x30) << 2)
    scales[:, 8:12] = (sc_u8[:, 4:8] & 0x0F) | ((mn_u8[:, 4:8] & 0x0F) << 4)
    eff_d = (d_val * sc_u8.astype(np.float32))[:, :, None]
    eff_dm = (dm_val * mn_u8.astype(np.float32))[:, :, None]
    safe_d = np.where(eff_d > 0, eff_d, np.float32(1.0))
    q = np.where(eff_d > 0, np.rint((x + eff_dm) / safe_d), 0).clip(0, 15).astype(np.uint8)
    q_pair = q.reshape(n_blocks, 4, 2, 32)
    qs = (q_pair[:, :, 0, :] | (q_pair[:, :, 1, :] << np.uint8(4))).reshape(n_blocks, 128)
    packed = np.concatenate(
        [d_f16.view(np.uint8), dm_f16.view(np.uint8), scales, qs], axis=1
    ).reshape(rows, (cols // 256) * 144)
    return cast(ByteArray, np.ascontiguousarray(packed))


def encode_q6_k(matrix: FloatArray) -> ByteArray:
    rows, cols = int(matrix.shape[0]), int(matrix.shape[1])
    x = np.ascontiguousarray(matrix, dtype=np.float32).reshape(-1, 16, 16)
    n_blocks = x.shape[0]
    sub_scale = np.abs(x).max(axis=-1) / np.float32(31.0)
    d_f16 = (sub_scale.max(axis=-1, keepdims=True) / np.float32(127.0)).astype(np.float16)
    d_val = d_f16.astype(np.float32)
    sc_i8 = (
        np.where(d_val > 0, np.rint(sub_scale / np.where(d_val > 0, d_val, 1.0)), 0)
        .clip(-127, 127)
        .astype(np.int8)
    )
    eff_d = (d_val * sc_i8.astype(np.float32))[:, :, None]
    safe_d = np.where(eff_d > 0, eff_d, np.float32(1.0))
    q = (np.where(eff_d > 0, np.rint(x / safe_d), 0).clip(-32, 31) + 32).astype(np.uint8)
    q8 = q.reshape(n_blocks, 2, 4, 32)
    ql = np.concatenate(
        [
            (q8[:, :, 0, :] & 0x0F) | ((q8[:, :, 2, :] & 0x0F) << np.uint8(4)),
            (q8[:, :, 1, :] & 0x0F) | ((q8[:, :, 3, :] & 0x0F) << np.uint8(4)),
        ],
        axis=2,
    ).reshape(n_blocks, 128)
    qh = (
        ((q8[:, :, 0, :] >> np.uint8(4)) & 0x03)
        | (((q8[:, :, 1, :] >> np.uint8(4)) & 0x03) << np.uint8(2))
        | (((q8[:, :, 2, :] >> np.uint8(4)) & 0x03) << np.uint8(4))
        | (((q8[:, :, 3, :] >> np.uint8(4)) & 0x03) << np.uint8(6))
    ).reshape(n_blocks, 64)
    packed = np.concatenate([ql, qh, sc_i8.view(np.uint8), d_f16.view(np.uint8)], axis=1).reshape(
        rows, (cols // 256) * 210
    )
    return cast(ByteArray, np.ascontiguousarray(packed))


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
        "I32": kinds.I32,
    }
    writer = gguf_api().GGUFWriter(None, "dflash")
    overrides = set(extra_meta) if extra_meta is not None else set()
    defaults: list[tuple[str, object]] = [
        ("dflash.embedding_length", geometry.hidden),
        ("dflash.feed_forward_length", geometry.intermediate),
        ("dflash.attention.head_count", geometry.heads),
        ("dflash.attention.head_count_kv", geometry.kv_heads),
        ("dflash.attention.key_length", geometry.head_dim),
        ("dflash.block_count", geometry.layers),
        ("dflash.block_size", geometry.slots),
        ("dflash.target_layers", list(TAPS)),
        ("dflash.attention.sliding_window", geometry.window),
        ("dflash.attention.layer_norm_rms_epsilon", geometry.epsilon),
        ("dflash.rope.freq_base", geometry.theta),
        ("tokenizer.ggml.mask_token_id", mask),
    ]
    all_meta = [(k, v) for k, v in defaults if k not in overrides]
    if extra_meta is not None:
        all_meta.extend(extra_meta.items())
    for key, value in all_meta:
        if isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, int):
            writer.add_uint32(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, list):
            writer.add_array(key, value)
    buffers: list[ByteArray] = []
    for name, (array, kind_name) in tensors.items():
        contiguous = cast(NativeArray, np.ascontiguousarray(array))
        writer.add_tensor(name, contiguous, raw_dtype=kind_map[kind_name])
        buffers.append(cast(ByteArray, contiguous.view(np.uint8).reshape(-1)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as sink:
        write_gguf(writer, sink, buffers)
    return path


def write_fake_quantizer(path: Path) -> Path:
    src = (
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        "from typing import cast\n"
        "import numpy as np\n"
        "FloatArray = np.ndarray\n"
        "ByteArray = np.ndarray\n"
        + inspect.getsource(encode_q4_k)
        + "\n"
        + inspect.getsource(encode_q6_k)
        + "\n"
        "_, _, qtype, rows_s, cols_s, src_p, dst_p = sys.argv\n"
        "mat = np.fromfile(src_p, dtype=np.float32).reshape(int(rows_s), int(cols_s))\n"
        "out = encode_q4_k(mat) if qtype == 'Q4_K' else encode_q6_k(mat)\n"
        "Path(dst_p).write_bytes(out.tobytes())\n"
    )
    atomic_write_bytes(path, src.encode("utf-8"))
    os.chmod(path, 0o755)
    return path


def write_capture_record(
    cell: Path,
    record_id: str,
    role: str,
    group: str,
    topic: str,
    tokens: list[int],
    prompt_tokens: int,
    eog: int,
    hidden: int,
    target_sha256: str,
    rng: np.random.Generator,
    feature_dtype: str = "float32",
    policy: str = "full15",
) -> Record:
    cell.mkdir(parents=True, exist_ok=True)
    is_half = feature_dtype == "float16"
    suffix = "f16" if is_half else "f32"
    files: list[Record] = []
    for tap in TAPS:
        arr = (rng.standard_normal((len(tokens), hidden)) * 0.2).astype(
            np.float16 if is_half else np.float32
        )
        fpath = cell / f"layer-{tap}.{suffix}"
        atomic_write_bytes(fpath, arr.tobytes())
        files.append(file_ref(fpath))
    positions = list(range(prompt_tokens - 1, len(tokens) - 1))
    labels = tokens[prompt_tokens:]
    meta: Record = {
        "input_tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "logit_positions": positions,
        "greedy_ids": labels,
        "eog_ids": [eog],
        "taps": list(TAPS),
        "feature_semantics": TAP_SEMANTICS,
        "feature_dtype": feature_dtype,
        "window_policy": policy,
        "target_sha256": target_sha256,
    }
    meta_path = cell / "training-metadata.json"
    atomic_write_bytes(meta_path, canonical_json(meta))
    return {
        "id": record_id,
        "source": "synthetic",
        "group": group,
        "topic": topic,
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
    expected = shapes(geom)
    source_tensors: dict[str, tuple[NativeArray, str]] = {}
    baseline_tensors: dict[str, tuple[NativeArray, str]] = {}
    for name, shape in expected.items():
        if len(shape) == 1:
            vec = (0.9 + rng.uniform(-0.1, 0.1, size=shape)).astype(np.float32)
            source_tensors[name] = (vec, "F32")
            baseline_tensors[name] = (vec, "F32")
            continue
        mat = (rng.standard_normal(shape) * 0.08).astype(np.float32)
        bf16 = gguf.quantize(mat, gguf.GGMLQuantizationType.BF16)
        source_tensors[name] = (bf16, "BF16")
        if is_ffn(name):
            decoded_bf16 = (
                gguf.dequantize(bf16, gguf.GGMLQuantizationType.BF16)
                .reshape(shape)
                .astype(np.float32)
            )
            qtype = "Q6_K" if name.endswith("ffn_down.weight") else "Q4_K"
            coded = encode_q6_k(decoded_bf16) if qtype == "Q6_K" else encode_q4_k(decoded_bf16)
            baseline_tensors[name] = (coded, qtype)
        elif is_table(name):
            qtype = "Q6_K" if name.endswith("attn_v.weight") else "Q4_K"
            coded = encode_q6_k(mat) if qtype == "Q6_K" else encode_q4_k(mat)
            baseline_tensors[name] = (coded, qtype)
    vocab_mat = (rng.standard_normal((vocab, geom.hidden)) * 0.1).astype(np.float32)
    vocab_tensors: dict[str, tuple[NativeArray, str]] = {
        "token_embd.weight": (encode_q4_k(vocab_mat), "Q4_K")
    }
    source_path = write_tiny_gguf(tmp / "source.gguf", geom, source_tensors, mask)
    baseline_path = write_tiny_gguf(tmp / "baseline.gguf", geom, baseline_tensors, mask)
    vocab_path = write_tiny_gguf(tmp / "vocab.gguf", geom, vocab_tensors, mask)
    target_sha = sha256_bytes(b"synthetic-target-v1")
    train_rows: list[Record] = []
    for idx in range(records):
        prompt_len = 5
        body = [int((idx * 7 + step * 3) % (eog - 2)) + 1 for step in range(prompt_len + 20)]
        tokens = body + [eog]
        train_rows.append(
            write_capture_record(
                tmp / "corpus" / f"train-{idx}",
                f"train-{idx}",
                "train",
                f"grp-train-{idx}",
                "code" if idx % 2 == 0 else "math",
                tokens,
                prompt_len,
                eog,
                geom.hidden,
                target_sha,
                rng,
                feature_dtype=feature_dtype,
            )
        )
    corpus_path = write_json(
        tmp / "corpus" / "corpus.json",
        {
            "schema": 1,
            "target_sha256": target_sha,
            "protected": ["heldout24"],
            "expected_train": records,
            "records": train_rows,
        },
    )
    dev_tokens = [int((step * 5 + 2) % (eog - 2)) + 1 for step in range(24)] + [eog]
    dev_row = write_capture_record(
        tmp / "dev" / "dev-0",
        "dev-0",
        "dev",
        "grp-dev-0",
        "code",
        dev_tokens,
        5,
        eog,
        geom.hidden,
        target_sha,
        rng,
        feature_dtype=feature_dtype,
    )
    dev_corpus_path = write_json(
        tmp / "dev" / "corpus.json",
        {
            "schema": 1,
            "target_sha256": target_sha,
            "protected": ["heldout24"],
            "expected_train": 0,
            "records": [dev_row],
        },
    )
    quantizer_path = write_fake_quantizer(tmp / "quantize-table")
    return TinyInputs(
        geometry=geom,
        vocab=vocab,
        mask=mask,
        eog=eog,
        source=source_path,
        baseline=baseline_path,
        vocabulary=vocab_path,
        corpus=corpus_path,
        dev_corpus=dev_corpus_path,
        quantizer=quantizer_path,
        target_sha256=target_sha,
    )


def build_tiny_w1m(
    geometry: Geometry, vocab: int = 32, seed: int = 7
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for name, shape in shapes(geometry).items():
        if len(shape) == 1:
            tensors[name] = torch.ones(shape, dtype=torch.float32)
        else:
            tensors[name] = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.08
    vocab_t = torch.randn((vocab, geometry.hidden), generator=gen, dtype=torch.float32) * 0.1
    return tensors, vocab_t
