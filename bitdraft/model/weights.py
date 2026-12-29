import gc
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO, Protocol, TypeAlias, cast

import gguf
import numpy as np
import torch
from torch import Tensor

from bitdraft.config import Features
from bitdraft.io import sha256_file
from bitdraft.model.w1m import W1M, Geometry, bound_latents

TAPS = (2, 6, 10, 14, 18, 22, 26, 30)
TABLE_SUFFIXES = (".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight")
SKIPPED_METADATA_PREFIXES = ("GGUF.", "dflash.w1ax.", "dflash.component.")

NativeArray: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.uint8 | np.int32 | np.float32]]"
PayloadBytes: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.uint8]]"
FloatArray: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.float32]]"


class ArrayLike(Protocol):
    def reshape(self, shape: tuple[int, ...]) -> "ArrayLike": ...
    def astype(self, dtype: str) -> "ArrayLike": ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    def tobytes(self) -> bytes: ...


class QuantType(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...


class TensorRecord(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def shape(self) -> Sequence[int]: ...
    @property
    def data(self) -> object: ...
    @property
    def tensor_type(self) -> QuantType: ...


class Field(Protocol):
    @property
    def types(self) -> Sequence[QuantType]: ...
    def contents(self) -> object: ...


class Reader(Protocol):
    @property
    def tensors(self) -> list[TensorRecord]: ...
    @property
    def fields(self) -> dict[str, Field]: ...


class GGUFWriterProto(Protocol):
    fout: list[BinaryIO] | None
    state: object

    def add_key_value(
        self, key: str, value: object, kind: object, subtype: object | None = None
    ) -> None: ...
    def add_uint32(self, key: str, value: int) -> None: ...
    def add_float32(self, key: str, value: float) -> None: ...
    def add_string(self, key: str, value: str) -> None: ...
    def add_bool(self, key: str, value: bool) -> None: ...
    def add_array(self, key: str, value: Sequence[object]) -> None: ...
    def add_tensor(self, key: str, value: NativeArray, raw_dtype: object) -> None: ...
    def write_header_to_file(self) -> None: ...
    def write_kv_data_to_file(self) -> None: ...
    def write_ti_data_to_file(self) -> None: ...
    def write_padding(self, output: BinaryIO, size: int) -> None: ...


class QuantTypes(Protocol):
    @property
    def F32(self) -> QuantType: ...
    @property
    def I32(self) -> QuantType: ...
    @property
    def Q4_0(self) -> QuantType: ...
    @property
    def Q4_K(self) -> QuantType: ...
    @property
    def Q6_K(self) -> QuantType: ...


class WriterStates(Protocol):
    @property
    def EMPTY(self) -> object: ...


class GGUFApi(Protocol):
    @property
    def GGMLQuantizationType(self) -> QuantTypes: ...
    @property
    def WriterState(self) -> WriterStates: ...
    def GGUFReader(self, path: str) -> Reader: ...
    def GGUFWriter(self, path: None, kind: str) -> GGUFWriterProto: ...
    def GGUFValueType(self, value: int) -> object: ...
    def dequantize(self, data: object, kind: object) -> ArrayLike: ...


def gguf_api() -> GGUFApi:
    return cast(GGUFApi, gguf)


def quant_type(kind_name: str) -> QuantType:
    kinds = gguf_api().GGMLQuantizationType
    mapping = {
        "F32": kinds.F32,
        "I32": kinds.I32,
        "Q4_0": kinds.Q4_0,
        "Q4_K": kinds.Q4_K,
        "Q6_K": kinds.Q6_K,
    }
    if kind_name not in mapping:
        raise ValueError("unsupported GGUF tensor type: " + kind_name)
    return mapping[kind_name]


def shapes(geometry: Geometry) -> dict[str, tuple[int, ...]]:
    cfg = geometry
    result: dict[str, tuple[int, ...]] = {
        "fc.weight": (cfg.hidden, cfg.hidden * cfg.taps),
        "enc.output_norm.weight": (cfg.hidden,),
        "output_norm.weight": (cfg.hidden,),
    }
    layer_shapes: dict[str, tuple[int, ...]] = {
        "attn_norm": (cfg.hidden,),
        "attn_q_norm": (cfg.head_dim,),
        "attn_k_norm": (cfg.head_dim,),
        "ffn_norm": (cfg.hidden,),
        "attn_q": (cfg.heads * cfg.head_dim, cfg.hidden),
        "attn_k": (cfg.kv_heads * cfg.head_dim, cfg.hidden),
        "attn_v": (cfg.kv_heads * cfg.head_dim, cfg.hidden),
        "attn_output": (cfg.hidden, cfg.heads * cfg.head_dim),
        "ffn_gate": (cfg.intermediate, cfg.hidden),
        "ffn_up": (cfg.intermediate, cfg.hidden),
        "ffn_down": (cfg.hidden, cfg.intermediate),
    }
    for index in range(cfg.layers):
        result.update({f"blk.{index}.{name}.weight": shape for name, shape in layer_shapes.items()})
    return result


def is_table(name: str) -> bool:
    return name == "fc.weight" or name.endswith(TABLE_SUFFIXES)


def is_ffn(name: str) -> bool:
    return ".ffn_" in name and not name.endswith("norm.weight")


def fusion_identity(operand: Tensor) -> str:
    value = operand.detach().to("cpu", torch.float32).contiguous()
    header: list[object] = ["fusion.operand", "float32", [int(d) for d in value.shape]]
    digest = hashlib.sha256(
        json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    )
    data = cast(FloatArray, value.numpy()).data.cast("B")
    for offset in range(0, len(data), 16 * 1024 * 1024):
        digest.update(data[offset : offset + 16 * 1024 * 1024])
    return digest.hexdigest()


def _decode_tensor(item: TensorRecord, shape: tuple[int, ...]) -> Tensor:
    decoded = np.ascontiguousarray(
        gguf_api().dequantize(item.data, item.tensor_type), dtype=np.float32
    ).reshape(shape)
    if not decoded.flags.writeable:
        decoded = decoded.copy()
    operand = torch.from_numpy(decoded)
    if not bool(torch.isfinite(operand).all()):
        raise ValueError("nonfinite tensor: " + item.name)
    return operand


def _tensor_map(reader: Reader, label: str) -> dict[str, TensorRecord]:
    records = {item.name: item for item in reader.tensors}
    if len(records) != len(reader.tensors):
        raise ValueError("duplicate tensors in " + label)
    return records


def _check_k_table(
    records: dict[str, TensorRecord], name: str, shape: tuple[int, ...]
) -> TensorRecord:
    item = records.get(name)
    if item is None or item.tensor_type.name not in {"Q4_K", "Q6_K"}:
        raise ValueError("Baseline table must be Q4_K or Q6_K: " + name)
    if tuple(int(v) for v in reversed(item.shape)) != shape:
        raise ValueError("Baseline table geometry mismatch: " + name)
    return item


def load_fc(baseline: Path, geometry: Geometry | None = None) -> tuple[Tensor, str]:
    cfg = Geometry() if geometry is None else geometry
    expected_shape = (cfg.hidden, cfg.hidden * cfg.taps)
    reader = gguf_api().GGUFReader(str(baseline))
    if isinstance(reader.fields, dict):
        reader.fields.clear()
    records = _tensor_map(reader, "Baseline")
    operand = _decode_tensor(_check_k_table(records, "fc.weight", expected_shape), expected_shape)
    del records, reader
    return operand, fusion_identity(operand)


def load_w1m(
    source: Path,
    baseline: Path,
    vocabulary: Path,
    geometry: Geometry | None = None,
    plain: bool = False,
    features: Features | None = None,
    latent_multiple: float | None = 3.0,
) -> W1M:
    cfg = Geometry() if geometry is None else geometry
    expected = shapes(cfg)
    api = gguf_api()
    source_reader = api.GGUFReader(str(source))
    source_records = _tensor_map(source_reader, "source")
    if set(source_records) != set(expected):
        raise ValueError("source tensor coverage mismatch")
    taps = source_reader.fields.get("dflash.target_layers")
    if taps is None or taps.contents() != list(TAPS):
        raise ValueError("target tap semantics mismatch")
    mask_field = source_reader.fields.get("tokenizer.ggml.mask_token_id")
    mask = None if mask_field is None else mask_field.contents()
    if type(mask) is not int:
        raise ValueError("invalid mask identity")
    gguf_meta: list[tuple[str, object, int, int | None]] = []
    for key, field in source_reader.fields.items():
        if key.startswith(SKIPPED_METADATA_PREFIXES) or key == "general.architecture":
            continue
        if not field.types:
            raise ValueError("source metadata has no declared type: " + key)
        gguf_meta.append(
            (
                key,
                field.contents(),
                field.types[0].value,
                field.types[-1].value if len(field.types) > 1 else None,
            )
        )
    if isinstance(source_reader.fields, dict):
        source_reader.fields.clear()
    tensors: dict[str, Tensor] = {}
    for name, shape in expected.items():
        item = source_records[name]
        if tuple(int(v) for v in reversed(item.shape)) != shape:
            raise ValueError("source tensor shape mismatch: " + name)
        if is_ffn(name) and item.tensor_type.name != "BF16":
            raise ValueError("FFN initialization requires original BF16 tensors: " + name)
        if not is_table(name):
            tensors[name] = _decode_tensor(item, shape)
    del source_records, source_reader
    gc.collect()
    baseline_reader = api.GGUFReader(str(baseline))
    if isinstance(baseline_reader.fields, dict):
        baseline_reader.fields.clear()
    baseline_records = _tensor_map(baseline_reader, "Baseline")
    native_codes: list[tuple[str, tuple[int, ...], str, bytes]] = []
    for name, shape in expected.items():
        if not is_table(name):
            continue
        item = _check_k_table(baseline_records, name, shape)
        tensors[name] = _decode_tensor(item, shape)
        coded = cast(ArrayLike, item.data)
        native_codes.append((name, coded.shape, item.tensor_type.name, coded.tobytes()))
    feed_forward_types = [
        (name, _check_k_table(baseline_records, name, expected[name]).tensor_type.name)
        for name in sorted(expected)
        if plain and is_ffn(name)
    ]
    del baseline_records, baseline_reader
    gc.collect()
    vocab_reader = api.GGUFReader(str(vocabulary))
    if isinstance(vocab_reader.fields, dict):
        vocab_reader.fields.clear()
    vocab_records = _tensor_map(vocab_reader, "vocabulary")
    selected = vocab_records.get("output.weight", vocab_records.get("token_embd.weight"))
    allowed_vocab = {"Q4_K", "Q6_K"} if plain else {"Q4_K"}
    if selected is None or selected.tensor_type.name not in allowed_vocab:
        raise ValueError("explicit " + "/".join(sorted(allowed_vocab)) + " vocabulary required")
    vocab_shape = tuple(int(v) for v in reversed(selected.shape))
    if len(vocab_shape) != 2 or vocab_shape[1] != cfg.hidden or not 0 <= mask < vocab_shape[0]:
        raise ValueError("vocabulary geometry mismatch")
    head = _decode_tensor(selected, vocab_shape)
    coded_head = cast(ArrayLike, selected.data)
    native_codes.append(
        ("output.weight", coded_head.shape, selected.tensor_type.name, coded_head.tobytes())
    )
    del selected, vocab_records, vocab_reader
    gc.collect()
    model = W1M(tensors, head, mask, cfg, plain=plain, features=features)
    del tensors, head
    gc.collect()
    model.source_sha256 = sha256_file(source)
    model.baseline_sha256 = sha256_file(baseline)
    model.vocabulary_sha256 = sha256_file(vocabulary)
    model.gguf_metadata = tuple(gguf_meta)
    model.native_codes = tuple(native_codes)
    model.feed_forward_types = tuple(feed_forward_types)
    if not plain and latent_multiple is not None:
        bound_latents(model, latent_multiple)
    return model
