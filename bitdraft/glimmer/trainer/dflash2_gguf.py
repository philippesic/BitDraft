from __future__ import annotations

import gc
import math
import os
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

import numpy as np
import torch
from gguf.constants import GGMLQuantizationType
from gguf.quants import quant_shape_from_byte_shape
from torch import Tensor

from bitdraft.config import Features
from bitdraft.io import Record, canonical_json, sha256_bytes, sha256_file, string
from bitdraft.model.export import (
    ExportTensor,
    _add_metadata,
    _f32,
    packed_signs,
    quantize_table,
    write_gguf,
)
from bitdraft.model.gguf_io import FastGGUFReader, FastGGUFWriter, FastTensor, open_gguf
from bitdraft.model.w1m import FeedForwardTable, Projection, bound_latents
from bitdraft.model.weights import (
    SKIPPED_METADATA_PREFIXES,
    ArrayLike,
    NativeArray,
    PayloadBytes,
    gguf_api,
)

from .dflash2_model import (
    DFlash2Control,
    DFlash2Geometry,
    DFlash2Layer,
    dflash2_shapes,
    is_dflash2_aux_frozen,
    is_dflash2_ffn,
    is_dflash2_quantized_table,
)

SKIPPED_DFLASH2_EXPORT_META = ("GGUF.", "dflash.w1ax.", "dflash.component.")
SUPPORTED_QUANT_TYPES: dict[str, GGMLQuantizationType] = {
    "F32": GGMLQuantizationType.F32,
    "F16": GGMLQuantizationType.F16,
    "BF16": GGMLQuantizationType.BF16,
    "I32": GGMLQuantizationType.I32,
    "Q4_0": GGMLQuantizationType.Q4_0,
    "Q4_K": GGMLQuantizationType.Q4_K,
    "Q6_K": GGMLQuantizationType.Q6_K,
    "Q8_0": GGMLQuantizationType.Q8_0,
}


def dflash2_quant_type(kind_name: str) -> GGMLQuantizationType:
    if kind_name not in SUPPORTED_QUANT_TYPES:
        raise ValueError("unsupported DFlash2 GGUF tensor type: " + kind_name)
    return SUPPORTED_QUANT_TYPES[kind_name]


def _decode_any_tensor(item: FastTensor, shape: tuple[int, ...]) -> Tensor:
    if item.tensor_type == GGMLQuantizationType.F32:
        decoded = np.ascontiguousarray(item.data, dtype=np.float32).reshape(shape)
    else:
        decoded = np.ascontiguousarray(
            gguf_api().dequantize(item.data, item.tensor_type), dtype=np.float32
        ).reshape(shape)
    if not decoded.flags.writeable:
        decoded = decoded.copy()
    operand = torch.from_numpy(decoded)
    if not bool(torch.isfinite(operand).all()):
        raise ValueError("nonfinite tensor: " + item.name)
    return operand


def _tensor_map(reader: FastGGUFReader, label: str) -> dict[str, FastTensor]:
    records = {item.name: item for item in reader.tensors}
    if len(records) != len(reader.tensors):
        raise ValueError("duplicate tensors in " + label)
    return records


def _geometry_from_reader(reader: FastGGUFReader) -> tuple[DFlash2Geometry, int]:
    def req_int(key: str) -> int:
        field = reader.fields.get(key)
        if field is None:
            raise ValueError("missing required GGUF metadata key: " + key)
        return int(field.contents())

    def opt_int(key: str, default: int) -> int:
        field = reader.fields.get(key)
        return default if field is None else int(field.contents())

    def opt_float(key: str, default: float) -> float:
        field = reader.fields.get(key)
        return default if field is None else float(field.contents())

    def opt_bool(key: str, default: bool) -> bool:
        field = reader.fields.get(key)
        return default if field is None else bool(field.contents())

    layers = req_int("dflash.block_count")
    taps_field = reader.fields.get("dflash.target_layers")
    if taps_field is None:
        raise ValueError("missing dflash.target_layers in GGUF metadata")
    target_layers = tuple(int(v) for v in taps_field.contents())

    swa_field = reader.fields.get("dflash.attention.sliding_window_pattern")
    if swa_field is not None:
        swa_pattern = tuple(bool(v) for v in swa_field.contents())
    else:
        swa_pattern = tuple(True for _ in range(layers))

    mask = req_int("tokenizer.ggml.mask_token_id")
    tied = opt_bool("dflash.component.tied", False)

    cfg = DFlash2Geometry(
        hidden=req_int("dflash.embedding_length"),
        intermediate=req_int("dflash.feed_forward_length"),
        heads=req_int("dflash.attention.head_count"),
        kv_heads=req_int("dflash.attention.head_count_kv"),
        head_dim=req_int("dflash.attention.key_length"),
        layers=layers,
        slots=opt_int("dflash.block_size", 16),
        target_layers=target_layers,
        window=opt_int("dflash.attention.sliding_window", 2048),
        swa_pattern=swa_pattern,
        epsilon=opt_float("dflash.attention.layer_norm_rms_epsilon", 1e-5),
        theta=opt_float("dflash.rope.freq_base", 500000.0),
        conv_kernel_size=opt_int("dflash.conv_kernel_size", 0),
        conv_group_size=opt_int("dflash.conv_group_size", 0),
        selector_rank=opt_int("dflash.selector_rank", 0),
        selector_top_k=opt_int("dflash.selector_top_k", 0),
        logit_scale=opt_float("dflash.logit_scale", 0.0),
        final_logit_softcapping=opt_float("dflash.final_logit_softcapping", 0.0),
        selector_softcap_after_correction=opt_bool(
            "dflash.selector_softcap_after_correction", False
        ),
        tie_word_embeddings=tied,
    )
    return cfg, mask


def decode_glimmer_tables(
    reader: FastGGUFReader,
    *,
    rows: tuple[int, ...] | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Tensor, Tensor]:
    records = _tensor_map(reader, "Glimmer target")
    emb = records["token_embd.weight"]
    head = records["output.weight"]
    scale = records.get("output.scale")
    if (
        emb.tensor_type.name != "Q8_0"
        or head.tensor_type.name != "NVFP4"
        or scale is None
        or scale.tensor_type.name != "F32"
        or scale.data.shape != (1,)
        or not math.isfinite(float(scale.data[0]))
        or scale.data[0] <= 0
        or head.shape.tolist() != emb.shape.tolist()
        or len(head.shape) != 2
        or dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("expected a Q8_0 embedding and NVFP4 head with positive output.scale")
    hidden, vocab = map(int, head.shape)
    if rows is not None and (
        not rows or any(type(i) is not int or not 0 <= i < vocab for i in rows)
    ):
        raise ValueError("invalid selected vocabulary rows")
    count = vocab if rows is None else len(rows)

    def decode(table: FastTensor, multiplier: float) -> Tensor:
        result = torch.empty((count, hidden), dtype=dtype)
        for start in range(0, count, 512):
            block = slice(start, start + 512)
            src = table.data[block] if rows is None else table.data[list(rows[block])]
            values = np.asarray(gguf_api().dequantize(src, table.tensor_type), dtype=np.float32)
            result[block].copy_(torch.from_numpy(values) * multiplier)
            if not bool(result[block].isfinite().all()):
                raise ValueError("nonfinite target table rows")
        return result

    return decode(emb, 1.0), decode(head, float(scale.data[0]))


def _load_target_tables(
    target_tables: Path,
    cfg: DFlash2Geometry,
    mask: int,
) -> tuple[Tensor, Tensor]:
    with open_gguf(target_tables) as reader:
        records = _tensor_map(reader, "target_tables")
        emb_item = records.get("token_embd.weight")
        out_item = records.get("output.weight")
        if emb_item is None and out_item is None:
            raise ValueError("target_tables GGUF missing token_embd.weight and output.weight")
        if cfg.tie_word_embeddings:
            chosen = out_item if out_item is not None else emb_item
            assert chosen is not None
            shape = tuple(int(v) for v in reversed(chosen.shape.tolist()))
            if len(shape) != 2 or shape[1] != cfg.hidden or not 0 <= mask < shape[0]:
                raise ValueError("tied target table geometry mismatch")
            table = _decode_any_tensor(chosen, shape)
            return table, table.clone()
        if emb_item is None or out_item is None:
            raise ValueError(
                "untied Glimmer DFlash2 requires both token_embd.weight and output.weight in target_tables"
            )
        emb_shape = tuple(int(v) for v in reversed(emb_item.shape.tolist()))
        out_shape = tuple(int(v) for v in reversed(out_item.shape.tolist()))
        if (
            emb_shape != out_shape
            or len(emb_shape) != 2
            or emb_shape[1] != cfg.hidden
            or not 0 <= mask < emb_shape[0]
        ):
            raise ValueError("untied target tables geometry mismatch")
        if out_item.tensor_type.name == "NVFP4":
            return decode_glimmer_tables(reader, dtype=torch.float32)
        tok_embd = _decode_any_tensor(emb_item, emb_shape)
        lm_head = _decode_any_tensor(out_item, out_shape)
        return tok_embd, lm_head


def load_dflash2_control(
    source: Path,
    baseline: Path,
    target_tables: Path,
    *,
    geometry: DFlash2Geometry | None = None,
    plain: bool = False,
    features: Features | None = None,
    latent_multiple: float | None = 3.0,
    gate_up_bits: int = 8,
    vocab_dtype: torch.dtype = torch.float32,
) -> DFlash2Control:
    gguf_meta: list[tuple[str, object, int, int | None]] = []
    gguf_raw_meta: list[tuple[str, bytes]] = []
    tensors: dict[str, Tensor] = {}
    native_codes: list[tuple[str, tuple[int, ...], str, bytes]] = []

    with open_gguf(source) as source_reader:
        inferred_cfg, mask = _geometry_from_reader(source_reader)
        cfg = inferred_cfg if geometry is None else geometry
        if cfg != inferred_cfg:
            raise ValueError("supplied DFlash2Geometry disagrees with source GGUF metadata")
        tok_embd, lm_head = _load_target_tables(target_tables, cfg, mask)
        vocab_size = int(lm_head.shape[0])
        expected = dflash2_shapes(cfg, vocab_size)

        source_records = _tensor_map(source_reader, "source")
        if set(source_records) != set(expected):
            missing = sorted(set(expected) - set(source_records))
            extra = sorted(set(source_records) - set(expected))
            raise ValueError(
                f"DFlash2 source tensor coverage mismatch (missing={missing[:5]}, extra={extra[:5]})"
            )
        for key, field in source_reader.fields.items():
            if key.startswith(SKIPPED_METADATA_PREFIXES) or key == "general.architecture":
                continue
            if not field.types:
                raise ValueError("source metadata has no declared type: " + key)
            if source_reader.endian == "<" and field.raw_kv is not None:
                gguf_raw_meta.append((key, bytes(field.raw_kv)))
            else:
                gguf_meta.append(
                    (
                        key,
                        field.contents(),
                        field.types[0].value,
                        field.types[-1].value if len(field.types) > 1 else None,
                    )
                )
        for name, shape in expected.items():
            source_item = source_records[name]
            if tuple(int(v) for v in reversed(source_item.shape.tolist())) != shape:
                raise ValueError(
                    f"source tensor shape mismatch for {name}: got {tuple(reversed(source_item.shape.tolist()))}, expected {shape}"
                )
            if is_dflash2_ffn(name) and source_item.tensor_type.name != "BF16":
                raise ValueError("FFN initialization requires original BF16 tensors: " + name)
            if not is_dflash2_quantized_table(name) and not is_dflash2_aux_frozen(name):
                tensors[name] = _decode_any_tensor(source_item, shape)
        del source_records
    gc.collect()

    with open_gguf(baseline) as baseline_reader:
        baseline_records = _tensor_map(baseline_reader, "baseline")
        for name, shape in expected.items():
            if is_dflash2_quantized_table(name):
                item = baseline_records.get(name)
                if item is None or item.tensor_type.name not in {"Q4_K", "Q6_K"}:
                    raise ValueError("baseline table must be Q4_K or Q6_K: " + name)
                if tuple(int(v) for v in reversed(item.shape.tolist())) != shape:
                    raise ValueError("baseline table geometry mismatch: " + name)
                tensors[name] = _decode_any_tensor(item, shape)
                coded = cast(ArrayLike, item.data)
                native_codes.append((name, coded.shape, item.tensor_type.name, coded.tobytes()))
            elif is_dflash2_aux_frozen(name):
                item = baseline_records.get(name)
                if item is None or item.tensor_type.name not in {"BF16", "F32", "F16"}:
                    raise ValueError("baseline DFlash2 conv/selector must be BF16/F16/F32: " + name)
                if tuple(int(v) for v in reversed(item.shape.tolist())) != shape:
                    raise ValueError("baseline conv/selector geometry mismatch: " + name)
                tensors[name] = _decode_any_tensor(item, shape)
                coded = cast(ArrayLike, item.data)
                native_codes.append((name, coded.shape, item.tensor_type.name, coded.tobytes()))
        feed_forward_types: list[tuple[str, str]] = []
        if plain:
            for name in sorted(expected):
                if is_dflash2_ffn(name):
                    item = baseline_records.get(name)
                    if item is None or item.tensor_type.name not in {"Q4_K", "Q6_K"}:
                        raise ValueError("plain baseline FFN must be Q4_K or Q6_K: " + name)
                    feed_forward_types.append((name, item.tensor_type.name))
        del baseline_records
    gc.collect()

    model = DFlash2Control(
        tensors,
        tok_embd,
        lm_head,
        mask,
        geometry=cfg,
        plain=plain,
        features=features,
        gate_up_bits=4 if plain else gate_up_bits,
        vocab_dtype=vocab_dtype,
    )
    del tensors, tok_embd, lm_head
    gc.collect()
    model.source_sha256 = sha256_file(source)
    model.baseline_sha256 = sha256_file(baseline)
    model.target_tables_sha256 = sha256_file(target_tables)
    if gguf_raw_meta:
        model.gguf_raw_metadata = tuple(gguf_raw_meta)
    else:
        model.gguf_metadata = tuple(gguf_meta)
    model.native_codes = tuple(native_codes)
    model.feed_forward_types = tuple(feed_forward_types)
    if not plain and latent_multiple is not None:
        bound_latents(model, latent_multiple)
    return model


def _expected_shape_any(tensor: ExportTensor) -> tuple[int, ...]:
    shape = tuple(int(v) for v in tensor.data.shape)
    kind = dflash2_quant_type(tensor.kind_name)
    if tensor.data.dtype == np.uint8:
        shape = tuple(int(v) for v in quant_shape_from_byte_shape(shape, kind))
    return tuple(reversed(shape))


def _bytes_equal(left: NativeArray, right: NativeArray) -> bool:
    a = np.ascontiguousarray(left).view(np.uint8).reshape(-1)
    b = np.ascontiguousarray(right).view(np.uint8).reshape(-1)
    return bool(np.array_equal(a, b))


def verify_dflash2_gguf(path: Path, expected: Sequence[ExportTensor]) -> None:
    with open_gguf(path) as reader:
        if len(reader.tensors) != len(expected):
            raise ValueError(
                f"GGUF readback tensor count mismatch: got {len(reader.tensors)}, expected {len(expected)}"
            )
        for item, wanted in zip(reader.tensors, expected, strict=True):
            if (
                item.name != wanted.name
                or item.tensor_type.name != wanted.kind_name
                or tuple(int(v) for v in item.shape.tolist()) != _expected_shape_any(wanted)
                or not _bytes_equal(cast(NativeArray, item.data), wanted.data)
            ):
                raise ValueError("GGUF readback verification failed: " + wanted.name)


def stream_dflash2_gguf(
    output: Path, writer: FastGGUFWriter, tensors: Sequence[ExportTensor]
) -> None:
    if len({t.name for t in tensors}) != len(tensors):
        raise ValueError("duplicate export tensor")
    for tensor in tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.kind)
    buffers = [
        cast(PayloadBytes, np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)) for t in tensors
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=output.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as sink:
            write_gguf(writer, sink, buffers)
            sink.flush()
            os.fsync(sink.fileno())
        verify_dflash2_gguf(tmp, tensors)
        os.replace(tmp, output)
        directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _model_norms(model: DFlash2Control) -> dict[str, Tensor]:
    norms: dict[str, Tensor] = {
        "enc.output_norm.weight": model.encoder_norm,
        "output_norm.weight": model.output_norm,
    }
    for index, module in enumerate(model.blocks):
        block = cast(DFlash2Layer, module)
        norms[f"blk.{index}.attn_norm.weight"] = block.attn_norm
        norms[f"blk.{index}.attn_q_norm.weight"] = block.q_norm
        norms[f"blk.{index}.attn_k_norm.weight"] = block.k_norm
        norms[f"blk.{index}.ffn_norm.weight"] = block.ffn_norm
    return norms


def _frozen_operands(model: DFlash2Control) -> dict[str, Tensor]:
    frozen: dict[str, Tensor] = {"fc.weight": model.fusion.operand}
    if model.geometry.has_selector:
        assert (
            model.selector_predecessor is not None
            and model.selector_successor is not None
            and model.selector_hidden is not None
        )
        frozen["selector_predecessor.weight"] = model.selector_predecessor
        frozen["selector_successor.weight"] = model.selector_successor
        frozen["selector_hidden.weight"] = model.selector_hidden.operand
    for index, module in enumerate(model.blocks):
        block = cast(DFlash2Layer, module)
        frozen[f"blk.{index}.attn_q.weight"] = block.query.operand
        frozen[f"blk.{index}.attn_k.weight"] = block.key.operand
        frozen[f"blk.{index}.attn_v.weight"] = block.value.operand
        frozen[f"blk.{index}.attn_output.weight"] = block.output.operand
        if model.geometry.has_conv:
            assert (
                block.attn_conv_base is not None
                and block.attn_conv_proj is not None
                and block.ffn_conv_base is not None
                and block.ffn_conv_proj is not None
            )
            frozen[f"blk.{index}.attn_conv_base"] = block.attn_conv_base
            frozen[f"blk.{index}.attn_conv_proj.weight"] = block.attn_conv_proj.operand
            frozen[f"blk.{index}.ffn_conv_base"] = block.ffn_conv_base
            frozen[f"blk.{index}.ffn_conv_proj.weight"] = block.ffn_conv_proj.operand
    return frozen


def _verify_native_operand(
    name: str,
    raw_shape: tuple[int, ...],
    kind_name: str,
    raw_bytes: bytes,
    operand: Tensor,
) -> tuple[NativeArray, GGMLQuantizationType]:
    native_kind = dflash2_quant_type(kind_name)
    if kind_name == "F32":
        array = cast(NativeArray, np.frombuffer(raw_bytes, dtype=np.float32).reshape(raw_shape))
        deq = np.ascontiguousarray(array, dtype=np.float32).reshape(tuple(operand.shape))
    elif kind_name == "F16":
        array = cast(NativeArray, np.frombuffer(raw_bytes, dtype=np.float16).reshape(raw_shape))
        deq = np.ascontiguousarray(array, dtype=np.float32).reshape(tuple(operand.shape))
    else:
        array = cast(NativeArray, np.frombuffer(raw_bytes, dtype=np.uint8).reshape(raw_shape))
        deq = np.ascontiguousarray(
            gguf_api().dequantize(array, native_kind).reshape(tuple(operand.shape)),
            dtype=np.float32,
        )
    if not deq.flags.writeable:
        deq = deq.copy()
    if not torch.equal(torch.from_numpy(deq), operand.detach().cpu().float()):
        raise ValueError("frozen execution/export operands disagree: " + name)
    return array, native_kind


def _verify_finite(model: DFlash2Control) -> None:
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.ndim == 2 and tensor.shape[0] > 4096:
            for start in range(0, tensor.shape[0], 4096):
                if not bool(torch.isfinite(tensor[start : start + 4096]).all()):
                    raise ValueError("nonfinite model tensor before export")
        elif not bool(torch.isfinite(tensor).all()):
            raise ValueError("nonfinite model tensor before export")


def export_dflash2_w1ax(
    model: DFlash2Control,
    output: Path,
    metadata: Record | None = None,
) -> Record:
    if model.plain:
        raise ValueError("W1Ax export requires one-bit feed-forward projections")
    _verify_finite(model)
    cfg = model.geometry
    api = gguf_api()
    kinds = api.GGMLQuantizationType
    writer = FastGGUFWriter(None, "dflash")
    if model.gguf_raw_metadata:
        for key, raw_kv in model.gguf_raw_metadata:
            if not key.startswith(SKIPPED_DFLASH2_EXPORT_META) and key != "general.architecture":
                writer.add_raw_field(key, raw_kv)
    else:
        for key, value, kind, subtype in model.gguf_metadata:
            if not key.startswith(SKIPPED_DFLASH2_EXPORT_META) and key != "general.architecture":
                writer.add_key_value(
                    key,
                    value,
                    api.GGUFValueType(kind),
                    api.GGUFValueType(subtype) if subtype is not None else None,
                )

    writer.add_string("dflash.w1ax.frozen_format", "dflash2-baseline-k-bf16")
    if model.baseline_sha256 is not None:
        writer.add_string("dflash.w1ax.frozen_baseline", model.baseline_sha256)
    extra = {} if metadata is None else dict(metadata)
    raw_hash = extra.pop("dflash.w1ax.config_hash", extra.pop("config_hash", None))
    config_hash = (
        string(raw_hash)
        if raw_hash is not None
        else sha256_bytes(
            canonical_json([model.source_sha256, model.baseline_sha256, model.target_tables_sha256])
        )
    )
    writer.add_uint32("dflash.w1ax.version", 2)
    writer.add_uint32("dflash.w1ax.activation_bits", 8)
    for key, config_value in {
        "profile": f"dflash2_ffn{cfg.layers * 3}",
        "bit_order": "little",
        "sign_rule": "nonnegative_is_one",
        "scale_rule": "f32_learned_nonnegative",
        "arithmetic": "affine_same_quantized_stream_v1",
        "a1": "signed_pm_bound_threshold0_nonnegative_positive_zero_row_scale0",
        "execution": "packed_signs_int8_codes_dp4a",
        "config_hash": config_hash,
    }.items():
        writer.add_string("dflash.w1ax." + key, config_value)
    # Official DFlash2 borrows target token_embd and lm_head via ctx_other (no private head).
    writer.add_bool("dflash.w1ax.private_head", False)
    writer.add_bool("dflash.component.tied", cfg.tie_word_embeddings)
    writer.add_array(
        "dflash.w1ax.tensors",
        sorted(
            f"blk.{i}.ffn_{p}.weight" for i in range(cfg.layers) for p in ("gate", "up", "down")
        ),
    )
    for key, value in extra.items():
        _add_metadata(writer, key, value)

    tensors: list[ExportTensor] = [
        ExportTensor(name, _f32(val), kinds.F32, "F32") for name, val in _model_norms(model).items()
    ]
    for index, module in enumerate(model.blocks):
        block = cast(DFlash2Layer, module)
        if (
            isinstance(block.gate, Projection)
            and isinstance(block.up, Projection)
            and (
                not torch.equal(block.gate.log_gain, block.up.log_gain)
                or not torch.equal(block.gate.log_clip, block.up.log_clip)
            )
        ):
            raise ValueError("gate and up projections must share gain and clip parameters")
        for part, projection in (("gate", block.gate), ("up", block.up), ("down", block.down)):
            if not isinstance(projection, Projection):
                raise ValueError("W1Ax export requires one-bit feed-forward projections")
            base = f"blk.{index}.ffn_{part}"
            bound = projection.log_clip.detach().float().cpu().exp()
            if not bool(torch.isfinite(bound)) or float(bound) <= 0:
                raise ValueError("invalid export clipping bound")
            writer.add_uint32(base + ".w1ax.bits", projection.bits)
            writer.add_uint32(base + ".w1ax.mode", 2)
            writer.add_float32(base + ".w1ax.clip", float(bound))
            tensors.append(
                ExportTensor(
                    base + ".w1a1_packed", packed_signs(projection.latent_sign), kinds.I32, "I32"
                )
            )
            tensors.append(
                ExportTensor(
                    base + ".w1a1_scale", _f32(projection.scale.clamp_min(0)), kinds.F32, "F32"
                )
            )
            tensors.append(
                ExportTensor(base + ".w1ax_midpoint", _f32(projection.midpoint), kinds.F32, "F32")
            )
            if part != "up":
                tensors.append(
                    ExportTensor(
                        base + ".w1ax_gain",
                        _f32(projection.log_gain.detach().float().cpu().exp()),
                        kinds.F32,
                        "F32",
                    )
                )

    frozen = _frozen_operands(model)
    cached = {name: (shape, kind, data) for name, shape, kind, data in model.native_codes}
    if len(cached) != len(model.native_codes) or set(cached) != set(frozen):
        raise ValueError("native frozen code coverage differs")
    for name, (raw_shape, kind_name, raw_bytes) in cached.items():
        array, native_kind = _verify_native_operand(
            name, raw_shape, kind_name, raw_bytes, frozen[name]
        )
        tensors.append(ExportTensor(name, array, native_kind, kind_name))

    stream_dflash2_gguf(output, writer, tensors)
    return {
        "path": str(output.resolve()),
        "sha256": sha256_file(output),
        "bytes": output.stat().st_size,
        "tensors": len(tensors),
        "format": "dflash2-w1ax-v2",
        "profile": f"dflash2_ffn{cfg.layers * 3}",
        "config_hash": config_hash,
    }


def export_dflash2_plain(
    model: DFlash2Control,
    baseline: Path,
    quantizer: Path,
    output: Path,
) -> Record:
    if not model.plain or len(model.feed_forward_types) != 3 * model.geometry.layers:
        raise ValueError("plain export requires a plain model with Baseline feed-forward types")
    _verify_finite(model)
    baseline_hash = sha256_file(baseline)
    if model.baseline_sha256 is not None and model.baseline_sha256 != baseline_hash:
        raise ValueError("Baseline file differs from the loaded model")
    kinds = gguf_api().GGMLQuantizationType
    with open_gguf(baseline) as reader:
        writer = FastGGUFWriter(None, "dflash")
        writer.copy_fields(reader, skip={"general.architecture"})

        def encode_ffn(entry: tuple[str, str]) -> tuple[str, tuple[str, NativeArray]]:
            name, kind_name = entry
            _, index_text, part, _ = name.split(".")
            block = cast(DFlash2Layer, model.blocks[int(index_text)])
            module = (
                block.gate if part == "ffn_gate" else block.up if part == "ffn_up" else block.down
            )
            if not isinstance(module, FeedForwardTable):
                raise ValueError("plain export requires FeedForwardTable modules")
            raw = quantize_table(quantizer, module.operand, kind_name)
            coded = cast(
                NativeArray,
                np.frombuffer(raw, dtype=np.uint8).reshape(int(module.operand.shape[0]), -1),
            )
            return name, (kind_name, coded)

        with ThreadPoolExecutor(max_workers=6) as pool:
            coded_ffn = dict(pool.map(encode_ffn, model.feed_forward_types))
        norms = _model_norms(model)
        live_frozen = _frozen_operands(model)
        cached_frozen = {
            name: (shape, kind, data) for name, shape, kind, data in model.native_codes
        }
        if set(cached_frozen) != set(live_frozen):
            raise ValueError("native frozen code coverage differs")
        for name, (raw_shape, kind_name, raw_bytes) in cached_frozen.items():
            _verify_native_operand(name, raw_shape, kind_name, raw_bytes, live_frozen[name])
        frozen_bytes = {name: data for name, (_, _, data) in cached_frozen.items()}

        tensors: list[ExportTensor] = []
        for item in reader.tensors:
            kind_name = item.tensor_type.name
            raw = cast(NativeArray, np.ascontiguousarray(cast(NativeArray, item.data)))
            if item.name in coded_ffn:
                coded_kind, coded = coded_ffn.pop(item.name)
                if coded_kind != kind_name or coded.shape != raw.view(np.uint8).shape:
                    raise ValueError("plain table type or geometry differs: " + item.name)
                tensors.append(
                    ExportTensor(item.name, coded, dflash2_quant_type(kind_name), kind_name)
                )
            elif item.name in norms:
                if kind_name != "F32":
                    raise ValueError("Baseline norm is not F32: " + item.name)
                tensors.append(
                    ExportTensor(item.name, _f32(norms.pop(item.name)), kinds.F32, "F32")
                )
            elif item.name in frozen_bytes:
                expected_raw = np.frombuffer(frozen_bytes.pop(item.name), dtype=np.uint8)
                if not np.array_equal(raw.view(np.uint8).reshape(-1), expected_raw):
                    raise ValueError("frozen Baseline tensor differs: " + item.name)
                tensors.append(
                    ExportTensor(item.name, raw, dflash2_quant_type(kind_name), kind_name)
                )
            else:
                raise ValueError("unexpected Baseline tensor: " + item.name)
        if coded_ffn or norms or frozen_bytes:
            raise ValueError("plain export coverage differs from Baseline")
        stream_dflash2_gguf(output, writer, tensors)
    return {
        "path": str(output.resolve()),
        "sha256": sha256_file(output),
        "bytes": output.stat().st_size,
        "tensors": len(tensors),
        "format": "dflash2-plain",
        "baseline_sha256": baseline_hash,
    }


def _unpack_signs(item: FastTensor, rows: int, cols: int) -> Tensor:
    if item.tensor_type != GGMLQuantizationType.I32:
        raise ValueError("w1a1_packed must be I32: " + item.name)
    raw_u8 = np.ascontiguousarray(item.data).view(np.uint8).reshape(rows, -1)
    bits = np.unpackbits(raw_u8, axis=-1, bitorder="little")[:, :cols]
    signs = np.where(bits != 0, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(signs)


def reload_dflash2_w1ax(
    exported_gguf: Path,
    target_tables: Path,
    *,
    vocab_dtype: torch.dtype = torch.float32,
) -> tuple[DFlash2Control, Record]:
    with open_gguf(exported_gguf) as reader:
        version_field = reader.fields.get("dflash.w1ax.version")
        if version_field is None or int(version_field.contents()) != 2:
            raise ValueError("exported GGUF is not w1ax version 2")
        cfg, mask = _geometry_from_reader(reader)
        tok_embd, lm_head = _load_target_tables(target_tables, cfg, mask)
        vocab_size = int(lm_head.shape[0])
        expected = dflash2_shapes(cfg, vocab_size)
        records = _tensor_map(reader, "exported_w1ax")

        declared_field = reader.fields.get("dflash.w1ax.tensors")
        if declared_field is None:
            raise ValueError("missing dflash.w1ax.tensors")
        declared = list(declared_field.contents())
        expected_ffn = sorted(
            f"blk.{i}.ffn_{p}.weight" for i in range(cfg.layers) for p in ("gate", "up", "down")
        )
        if declared != expected_ffn:
            raise ValueError("dflash.w1ax.tensors mismatch")

        gate_up_bits = int(reader.fields["blk.0.ffn_gate.w1ax.bits"].contents())
        tensors: dict[str, Tensor] = {}
        native_codes: list[tuple[str, tuple[int, ...], str, bytes]] = []
        for name, shape in expected.items():
            if is_dflash2_ffn(name):
                tensors[name] = torch.zeros(shape, dtype=torch.float32)
                continue
            item = records.get(name)
            if item is None:
                raise ValueError("missing non-FFN tensor in exported w1ax GGUF: " + name)
            tensors[name] = _decode_any_tensor(item, shape)
            if is_dflash2_quantized_table(name) or is_dflash2_aux_frozen(name):
                coded = cast(ArrayLike, item.data)
                native_codes.append((name, coded.shape, item.tensor_type.name, coded.tobytes()))

        model = DFlash2Control(
            tensors,
            tok_embd,
            lm_head,
            mask,
            geometry=cfg,
            plain=False,
            gate_up_bits=gate_up_bits,
            vocab_dtype=vocab_dtype,
        )
        model.native_codes = tuple(native_codes)

        # Populate binary FFN projections verbatim from exported w1ax-v2 tensors & metadata.
        with torch.no_grad():
            for index, module in enumerate(model.blocks):
                block = cast(DFlash2Layer, module)
                assert (
                    isinstance(block.gate, Projection)
                    and isinstance(block.up, Projection)
                    and isinstance(block.down, Projection)
                )
                for part, proj, rows, cols in (
                    ("gate", block.gate, cfg.intermediate, cfg.hidden),
                    ("up", block.up, cfg.intermediate, cfg.hidden),
                    ("down", block.down, cfg.hidden, cfg.intermediate),
                ):
                    base = f"blk.{index}.ffn_{part}"
                    bits = int(reader.fields[base + ".w1ax.bits"].contents())
                    mode = int(reader.fields[base + ".w1ax.mode"].contents())
                    clip = float(reader.fields[base + ".w1ax.clip"].contents())
                    if mode != 2 or not math.isfinite(clip) or clip <= 0:
                        raise ValueError("invalid w1ax quantizer metadata for " + base)
                    if bits != proj.bits:
                        raise ValueError("inconsistent w1ax.bits across layers for " + base)
                    signs = _unpack_signs(records[base + ".w1a1_packed"], rows, cols)
                    scale = _decode_any_tensor(records[base + ".w1a1_scale"], (rows,))
                    midpoint = _decode_any_tensor(records[base + ".w1ax_midpoint"], (rows,))
                    proj.latent_sign.copy_(signs)
                    proj.scale.copy_(scale)
                    proj.midpoint.copy_(midpoint)
                    if part != "up":
                        gain = _decode_any_tensor(records[base + ".w1ax_gain"], (cols,))
                        proj.log_gain.copy_(gain.log())
                        proj.log_clip.fill_(math.log(clip))
                    else:
                        if base + ".w1ax_gain" in records:
                            raise ValueError("unexpected up w1ax_gain tensor: " + base)

        meta_summary: Record = {
            "path": str(exported_gguf.resolve()),
            "sha256": sha256_file(exported_gguf),
            "tensors": len(records),
            "profile": str(reader.fields["dflash.w1ax.profile"].contents()),
            "w1ax_version": int(version_field.contents()),
            "gate_up_bits": gate_up_bits,
            "private_head": bool(reader.fields["dflash.w1ax.private_head"].contents()),
            "tied": bool(reader.fields["dflash.component.tied"].contents()),
            "target_layers": list(cfg.target_layers),
            "conv_kernel_size": cfg.conv_kernel_size,
            "selector_rank": cfg.selector_rank,
        }
    return model, meta_summary


def reload_dflash2_plain(
    exported_gguf: Path,
    target_tables: Path,
    *,
    vocab_dtype: torch.dtype = torch.float32,
) -> tuple[DFlash2Control, Record]:
    with open_gguf(exported_gguf) as reader:
        if "dflash.w1ax.version" in reader.fields:
            raise ValueError("expected plain DFlash2 GGUF, got w1ax")
        cfg, mask = _geometry_from_reader(reader)
        tok_embd, lm_head = _load_target_tables(target_tables, cfg, mask)
        vocab_size = int(lm_head.shape[0])
        expected = dflash2_shapes(cfg, vocab_size)
        records = _tensor_map(reader, "exported_plain")
        if set(records) != set(expected):
            raise ValueError("plain GGUF tensor coverage mismatch")
        tensors = {
            name: _decode_any_tensor(records[name], shape) for name, shape in expected.items()
        }
        model = DFlash2Control(
            tensors,
            tok_embd,
            lm_head,
            mask,
            geometry=cfg,
            plain=True,
            gate_up_bits=4,
            vocab_dtype=vocab_dtype,
        )
        summary: Record = {
            "path": str(exported_gguf.resolve()),
            "sha256": sha256_file(exported_gguf),
            "tensors": len(records),
            "format": "dflash2-plain",
            "target_layers": list(cfg.target_layers),
        }
    return model, summary
