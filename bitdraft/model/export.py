import os
import subprocess
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np
import torch
from torch import Tensor

from bitdraft.io import Record, canonical_json, sha256_bytes, sha256_file, string
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf
from bitdraft.model.w1m import W1M, FeedForwardTable, Layer, Projection
from bitdraft.model.weights import (
    FloatArray,
    GGUFWriterProto,
    NativeArray,
    PayloadBytes,
    gguf_api,
    quant_type,
)

PACKED_BLOCKS: dict[str, tuple[int, int]] = {
    "Q4_0": (32, 18),
    "Q4_K": (256, 144),
    "Q6_K": (256, 210),
}
QUANTIZER_BLOCKS: dict[str, int] = {"Q4_K": 144, "Q6_K": 210}
SKIPPED_META = ("GGUF.", "dflash.w1ax.", "dflash.component.")


@dataclass(frozen=True)
class ExportTensor:
    name: str
    data: NativeArray
    kind: object
    kind_name: str


def packed_signs(weight: Tensor) -> PayloadBytes:
    if weight.dtype != torch.float32 or weight.ndim != 2 or not bool(torch.isfinite(weight).all()):
        raise ValueError("finite F32 sign matrix required")
    signs = torch.nn.functional.pad(weight.detach().cpu() >= 0, (0, (-weight.shape[1]) % 32))
    array = cast("np.ndarray[tuple[int, ...], np.dtype[np.bool_]]", signs.numpy())
    return cast(PayloadBytes, np.packbits(array, axis=-1, bitorder="little"))


def write_gguf(writer: GGUFWriterProto, stream: BinaryIO, buffers: Sequence[PayloadBytes]) -> None:
    writer.fout = [stream]
    writer.state = gguf_api().WriterState.EMPTY
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.write_padding(stream, stream.tell())
    for view in buffers:
        flat = cast(PayloadBytes, view.view(np.uint8).reshape(-1))
        raw = flat.data.cast("B")
        for offset in range(0, raw.nbytes, 1024 * 1024):
            stream.write(raw[offset : offset + 1024 * 1024])
        writer.write_padding(stream, raw.nbytes)


def _bytes_equal(left: NativeArray, right: NativeArray) -> bool:
    a = np.ascontiguousarray(left).view(np.uint8).reshape(-1)
    b = np.ascontiguousarray(right).view(np.uint8).reshape(-1)
    return bool(np.array_equal(a, b))


def _expected_shape(tensor: ExportTensor) -> tuple[int, ...]:
    shape = tuple(int(v) for v in tensor.data.shape)
    if tensor.kind_name in PACKED_BLOCKS:
        block, width = PACKED_BLOCKS[tensor.kind_name]
        shape = (*shape[:-1], shape[-1] // width * block)
    elif tensor.kind_name == "I32" and tensor.data.dtype == np.uint8:
        shape = (*shape[:-1], shape[-1] // 4)
    return tuple(reversed(shape))


def verify_gguf(path: Path, expected: Sequence[ExportTensor]) -> None:
    with open_gguf(path) as reader:
        if len(reader.tensors) != len(expected):
            raise ValueError("GGUF readback tensor count mismatch")
        for item, wanted in zip(reader.tensors, expected, strict=True):
            if (
                item.name != wanted.name
                or item.tensor_type.name != wanted.kind_name
                or tuple(int(v) for v in item.shape.tolist()) != _expected_shape(wanted)
                or not _bytes_equal(cast(NativeArray, item.data), wanted.data)
            ):
                raise ValueError("GGUF readback verification failed: " + wanted.name)


def stream_gguf(output: Path, writer: GGUFWriterProto, tensors: Sequence[ExportTensor]) -> None:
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
        verify_gguf(tmp, tensors)
        os.replace(tmp, output)
        directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def quantize_table(binary: Path, tensor: Tensor, qtype: str) -> bytes:
    if (
        qtype not in QUANTIZER_BLOCKS
        or tensor.dtype != torch.float32
        or tensor.ndim != 2
        or not bool(torch.isfinite(tensor).all())
    ):
        raise ValueError("finite F32 2D tensor and Q4_K or Q6_K type required")
    rows, columns = int(tensor.shape[0]), int(tensor.shape[1])
    if rows < 1 or columns < 256 or columns % 256:
        raise ValueError("table columns must be a positive multiple of 256")
    with tempfile.TemporaryDirectory(prefix="quantize-table-") as directory:
        root = Path(directory)
        source_path, output_path = root / "input.f32", root / "output.bin"
        cast(FloatArray, tensor.detach().cpu().contiguous().numpy()).tofile(source_path)
        completed = subprocess.run(
            [
                str(binary),
                "F32",
                qtype,
                str(rows),
                str(columns),
                str(source_path),
                str(output_path),
            ],
            capture_output=True,
            check=False,
            timeout=3600,
        )
        if completed.returncode != 0:
            raise ValueError("table quantizer failed: " + completed.stderr.decode(errors="replace"))
        data = output_path.read_bytes()
    if len(data) != rows * (columns // 256) * QUANTIZER_BLOCKS[qtype]:
        raise ValueError("table quantizer output size differs")
    return data


def _f32(value: Tensor) -> NativeArray:
    if not bool(torch.isfinite(value).all()):
        raise ValueError("nonfinite export operand")
    return cast(NativeArray, value.detach().float().cpu().contiguous().numpy())


def _add_metadata(writer: GGUFWriterProto, key: str, value: object) -> None:
    if isinstance(value, bool):
        writer.add_bool(key, value)
    elif isinstance(value, int):
        writer.add_uint32(key, value)
    elif isinstance(value, float):
        writer.add_float32(key, value)
    elif isinstance(value, str):
        writer.add_string(key, value)
    elif isinstance(value, list):
        writer.add_array(key, cast(list[object], value))
    else:
        raise ValueError("unsupported export metadata value for " + key)


def _model_norms(model: W1M) -> dict[str, Tensor]:
    norms: dict[str, Tensor] = {
        "enc.output_norm.weight": model.encoder_norm,
        "output_norm.weight": model.output_norm,
    }
    for index, module in enumerate(model.blocks):
        block = cast(Layer, module)
        norms[f"blk.{index}.attn_norm.weight"] = block.attn_norm
        norms[f"blk.{index}.attn_q_norm.weight"] = block.q_norm
        norms[f"blk.{index}.attn_k_norm.weight"] = block.k_norm
        norms[f"blk.{index}.ffn_norm.weight"] = block.ffn_norm
    return norms


def _verify_finite(model: W1M) -> None:
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.ndim == 2 and tensor.shape[0] > 4096:
            # Scan large 2D tables (e.g. 248K x 2560 vocab) in row chunks to avoid a ~3 GiB VRAM spike.
            for start in range(0, tensor.shape[0], 4096):
                if not bool(torch.isfinite(tensor[start : start + 4096]).all()):
                    raise ValueError("nonfinite model tensor before export")
        elif not bool(torch.isfinite(tensor).all()):
            raise ValueError("nonfinite model tensor before export")


def _verify_frozen_operand(
    name: str,
    raw_shape: tuple[int, ...],
    kind_name: str,
    raw_bytes: bytes,
    operand: Tensor,
) -> tuple[NativeArray, object]:
    api = gguf_api()
    array = cast(NativeArray, np.frombuffer(raw_bytes, dtype=np.uint8).reshape(raw_shape))
    native_kind = quant_type(kind_name)
    if len(raw_shape) == 2 and operand.ndim == 2 and raw_shape[0] == operand.shape[0]:
        # Verify large frozen tables (e.g. 248K x 2560 Q4_K vocab) in bounded row chunks
        # to avoid a multi-GB peak RAM spike while keeping bit-exact verification.
        rows_total = raw_shape[0]
        cols_total = int(operand.shape[1])
        for r0 in range(0, rows_total, 4096):
            r1 = min(rows_total, r0 + 4096)
            deq = np.ascontiguousarray(
                api.dequantize(array[r0:r1], native_kind).reshape((r1 - r0, cols_total)),
                dtype=np.float32,
            )
            if not torch.equal(torch.from_numpy(deq), operand[r0:r1].detach().cpu()):
                raise ValueError("frozen execution/export operands disagree: " + name)
    else:
        deq = np.ascontiguousarray(
            api.dequantize(array, native_kind).reshape(tuple(operand.shape)), dtype=np.float32
        )
        if not torch.equal(torch.from_numpy(deq), operand.detach().cpu()):
            raise ValueError("frozen execution/export operands disagree: " + name)
    return array, native_kind


def _frozen_tables(model: W1M, *, include_vocabulary: bool) -> dict[str, Tensor]:
    frozen: dict[str, Tensor] = {"fc.weight": model.fusion.operand}
    if include_vocabulary:
        frozen["output.weight"] = model.vocabulary
    for index, module in enumerate(model.blocks):
        block = cast(Layer, module)
        for part, operand in (
            ("attn_q", block.query.operand),
            ("attn_k", block.key.operand),
            ("attn_v", block.value.operand),
            ("attn_output", block.output.operand),
        ):
            frozen[f"blk.{index}.{part}.weight"] = operand
    return frozen


def export_w1m(model: W1M, output: Path, metadata: Record | None = None) -> Record:
    if model.plain:
        raise ValueError("W1Ax export requires one-bit feed-forward projections")
    _verify_finite(model)
    api = gguf_api()
    kinds = api.GGMLQuantizationType
    writer = FastGGUFWriter(None, "dflash")
    if model.gguf_raw_metadata:
        for key, raw_kv in model.gguf_raw_metadata:
            if not key.startswith(SKIPPED_META) and key != "general.architecture":
                writer.add_raw_field(key, raw_kv)
    else:
        for key, value, kind, subtype in model.gguf_metadata:
            if not key.startswith(SKIPPED_META) and key != "general.architecture":
                writer.add_key_value(
                    key,
                    value,
                    api.GGUFValueType(kind),
                    api.GGUFValueType(subtype) if subtype is not None else None,
                )
    writer.add_string("dflash.w1ax.frozen_format", "baseline-k")
    if model.baseline_sha256 is not None:
        writer.add_string("dflash.w1ax.frozen_baseline", model.baseline_sha256)
    extra = {} if metadata is None else dict(metadata)
    raw_hash = extra.pop("dflash.w1ax.config_hash", extra.pop("config_hash", None))
    config_hash = (
        string(raw_hash)
        if raw_hash is not None
        else sha256_bytes(
            canonical_json([model.source_sha256, model.baseline_sha256, model.vocabulary_sha256])
        )
    )
    writer.add_uint32("dflash.w1ax.version", 2)
    writer.add_uint32("dflash.w1ax.activation_bits", 8)
    for key, config_value in {
        "profile": "ffn" + str(model.geometry.layers * 3),
        "bit_order": "little",
        "sign_rule": "nonnegative_is_one",
        "scale_rule": "f32_learned_nonnegative",
        "arithmetic": "affine_same_quantized_stream_v1",
        "a1": "signed_pm_bound_threshold0_nonnegative_positive_zero_row_scale0",
        "execution": "packed_signs_int8_codes_dp4a",
        "config_hash": config_hash,
    }.items():
        writer.add_string("dflash.w1ax." + key, config_value)
    writer.add_bool("dflash.w1ax.private_head", True)
    writer.add_bool("dflash.component.tied", True)
    writer.add_array(
        "dflash.w1ax.tensors",
        sorted(
            f"blk.{i}.ffn_{p}.weight"
            for i in range(model.geometry.layers)
            for p in ("gate", "up", "down")
        ),
    )
    for key, value in extra.items():
        _add_metadata(writer, key, value)
    tensors: list[ExportTensor] = [
        ExportTensor(name, _f32(val), kinds.F32, "F32") for name, val in _model_norms(model).items()
    ]
    frozen = _frozen_tables(model, include_vocabulary=True)
    for index, module in enumerate(model.blocks):
        block = cast(Layer, module)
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
    cached = {name: (shape, kind, data) for name, shape, kind, data in model.native_codes}
    if len(cached) != len(model.native_codes) or set(cached) != set(frozen):
        raise ValueError("native frozen code coverage differs")
    for name, (raw_shape, kind_name, raw_bytes) in cached.items():
        array, native_kind = _verify_frozen_operand(
            name, raw_shape, kind_name, raw_bytes, frozen[name]
        )
        tensors.append(ExportTensor(name, array, native_kind, kind_name))
    stream_gguf(output, writer, tensors)
    return {
        "path": str(output.resolve()),
        "sha256": sha256_file(output),
        "bytes": output.stat().st_size,
        "tensors": len(tensors),
        "format": "w1ax-v2",
        "config_hash": config_hash,
    }


def export_plain(model: W1M, baseline: Path, quantizer: Path, output: Path) -> Record:
    if not model.plain or len(model.feed_forward_types) != 3 * model.geometry.layers:
        raise ValueError("plain export requires a plain model with Baseline feed-forward types")
    _verify_finite(model)
    baseline_hash = sha256_file(baseline)
    if model.baseline_sha256 is not None and model.baseline_sha256 != baseline_hash:
        raise ValueError("Baseline file differs from the loaded model")
    api = gguf_api()
    with open_gguf(baseline) as reader:
        writer = FastGGUFWriter(None, "dflash")
        writer.copy_fields(reader, skip={"general.architecture"})

        def encode_ffn(entry: tuple[str, str]) -> tuple[str, tuple[str, NativeArray]]:
            name, kind_name = entry
            _, index_text, part, _ = name.split(".")
            block = cast(Layer, model.blocks[int(index_text)])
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
        live_frozen = _frozen_tables(model, include_vocabulary=False)
        cached_frozen = {
            name: (shape, kind, data)
            for name, shape, kind, data in model.native_codes
            if name != "output.weight"
        }
        if set(cached_frozen) != set(live_frozen):
            raise ValueError("native frozen code coverage differs")
        for name, (raw_shape, kind_name, raw_bytes) in cached_frozen.items():
            _verify_frozen_operand(name, raw_shape, kind_name, raw_bytes, live_frozen[name])
        frozen = {name: data for name, (_, _, data) in cached_frozen.items()}
        kinds = api.GGMLQuantizationType
        tensors: list[ExportTensor] = []
        for item in reader.tensors:
            kind_name = item.tensor_type.name
            raw = cast(NativeArray, np.ascontiguousarray(cast(NativeArray, item.data)))
            if item.name in coded_ffn:
                coded_kind, coded = coded_ffn.pop(item.name)
                if coded_kind != kind_name or coded.shape != raw.view(np.uint8).shape:
                    raise ValueError("plain table type or geometry differs: " + item.name)
                tensors.append(ExportTensor(item.name, coded, quant_type(kind_name), kind_name))
            elif item.name in norms:
                if kind_name != "F32":
                    raise ValueError("Baseline normalization weight is not F32: " + item.name)
                tensors.append(
                    ExportTensor(item.name, _f32(norms.pop(item.name)), kinds.F32, "F32")
                )
            elif item.name in frozen:
                expected_raw = np.frombuffer(frozen.pop(item.name), dtype=np.uint8)
                if not np.array_equal(raw.view(np.uint8).reshape(-1), expected_raw):
                    raise ValueError("frozen Baseline table differs from execution: " + item.name)
                tensors.append(ExportTensor(item.name, raw, quant_type(kind_name), kind_name))
            else:
                raise ValueError("unexpected Baseline tensor: " + item.name)
        if coded_ffn or norms or frozen:
            raise ValueError("plain export coverage differs from the Baseline file")
        stream_gguf(output, writer, tensors)
    return {
        "path": str(output.resolve()),
        "sha256": sha256_file(output),
        "bytes": output.stat().st_size,
        "tensors": len(tensors),
        "format": "plain",
        "baseline_sha256": baseline_hash,
    }
