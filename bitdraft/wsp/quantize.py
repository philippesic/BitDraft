from __future__ import annotations

import gc
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeAlias, cast

import gguf
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

import bitdraft.data.isolation as isolation
from bitdraft.clock import now
from bitdraft.io import Record, integer, number, read_json, record, sequence, string
from bitdraft.model.a8 import validate_w1ax_v2_contract
from bitdraft.model.gguf_io import open_gguf
from bitdraft.wsp.formats import (
    decode_matrix,
    encode_sparse_residuals,
    load_package,
    pack_bits_1,
    pack_int_codes,
    save_package,
    tensor_sha256,
)

DEFAULT_MASK_TOKEN_ID = 248077
DEFAULT_FC_TAPS: tuple[tuple[str, int, int], ...] = (
    ("binary_affine", 1, 128),
    ("binary_affine", 1, 128),
    ("binary_affine", 1, 128),
    ("binary_affine", 1, 128),
    ("two_plane", 2, 128),
    ("int_group", 3, 128),
    ("int_group", 3, 128),
    ("unchanged", 4, 128),
)

U8Array: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.uint8]]"
F16Array: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.float16]]"
F32Array: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.float32]]"


class _GgufKind(Protocol):
    @property
    def name(self) -> str: ...


class _GgufField(Protocol):
    def contents(self) -> object: ...


class _GgufTypes(Protocol):
    @property
    def F32(self) -> object: ...


class _GgufAPI(Protocol):
    @property
    def GGMLQuantizationType(self) -> _GgufTypes: ...
    def dequantize(self, data: object, _kind: object, /) -> F32Array: ...


@dataclass(frozen=True)
class WspGeometry:
    hidden: int = 2560
    intermediate: int = 9216
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    layers: int = 6
    slots: int = 16
    taps: int = 8
    window: int = 4096
    epsilon: float = 1e-6
    theta: float = 1e7


@dataclass
class FFNLayerWeights:
    gate_signs: Tensor
    gate_scale: Tensor
    gate_mid: Tensor
    up_signs: Tensor
    up_scale: Tensor
    up_mid: Tensor
    gu_gain: Tensor
    gu_clip: float
    gu_bits: int
    down_signs: Tensor
    down_scale: Tensor
    down_mid: Tensor
    down_gain: Tensor
    down_clip: float
    down_bits: int


@dataclass
class AttnLayerWeights:
    attn_norm: Tensor
    q_norm: Tensor
    k_norm: Tensor
    ffn_norm: Tensor
    q_weight: Tensor
    k_weight: Tensor
    v_weight: Tensor
    o_weight: Tensor


@dataclass
class ReleaseBundle:
    geometry: WspGeometry
    fc_weight: Tensor
    enc_norm: Tensor
    out_norm: Tensor
    attn_layers: list[AttnLayerWeights]
    ffn_layers: list[FFNLayerWeights]
    shortlist_ids: tuple[int, ...]
    shortlist_rows: Tensor
    shortlist_map: dict[int, int]
    mask_token_id: int
    target_embd_raw: U8Array | None
    target_embd_kind: _GgufKind | None
    gguf_tensor_bytes: dict[str, int]
    file_bytes: int
    reference_digests: dict[str, str]


@dataclass(frozen=True)
class WspCapture:
    tokens: tuple[int, ...]
    features: Tensor
    anchors: tuple[int, ...]
    labels_by_anchor: dict[int, tuple[int, ...]]
    fused: bool


def _solve(a: Tensor, b: Tensor) -> Tensor:
    return cast(Tensor, torch.linalg.solve(a, b))


def _cholesky(a: Tensor, upper: bool = False) -> Tensor:
    return cast(Tensor, torch.linalg.cholesky(a, upper=upper))


def _unique(x: Tensor) -> Tensor:
    return cast(Tensor, torch.unique(x))


def default_attn_policy(layers: int = 6) -> dict[str, tuple[str, int]]:
    policy: dict[str, tuple[str, int]] = {}
    for layer in range(layers):
        policy[f"blk.{layer}.attn_q.weight"] = ("int_group", 2)
        policy[f"blk.{layer}.attn_k.weight"] = ("int_group", 2)
        policy[f"blk.{layer}.attn_v.weight"] = (
            "int_group",
            3 if layer in (0, 1, layers - 1) else 2,
        )
        policy[f"blk.{layer}.attn_output.weight"] = ("int_group", 3 if layer < 3 else 2)
    return policy


def rms(value: Tensor, weight: Tensor, epsilon: float) -> Tensor:
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon) * weight


def rope(value: Tensor, positions: Tensor, theta: float) -> Tensor:
    width = value.shape[-1]
    freq = torch.full((), theta, dtype=torch.float32, device=value.device).pow(
        -torch.arange(0, width, 2, dtype=torch.float32, device=value.device) / width
    )
    angle = torch.cat((positions.float()[:, None] * freq,) * 2, -1)[:, None, :]
    half = width // 2
    rotated = torch.cat((-value[..., half:], value[..., :half]), -1)
    return value * angle.cos() + rotated * angle.sin()


def cache_storage(value: Tensor) -> Tensor:
    rounded = value.half().float()
    if not bool(torch.isfinite(rounded).all()):
        raise ValueError("F16 cache storage overflow")
    return value + (rounded - value).detach()


def q8_1_quantize(x: Tensor) -> Tensor:
    blocks = x.float().reshape(-1, 32)
    d = blocks.abs().amax(dim=-1, keepdim=True) / 127.0
    safe_d = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.where(d > 0, (blocks / safe_d).round().clamp(-127.0, 127.0), torch.zeros_like(blocks))
    return (q * d.half().float()).reshape(x.shape)


def _q4_k_round(value: Tensor) -> Tensor:
    x = value.reshape(-1, 8, 32)
    weights = x.square().mean(-1, keepdim=True).sqrt() + x.abs()
    low = x.amin(-1, keepdim=True).clamp_max(0)
    span = x.amax(-1, keepdim=True) - low
    flat = span <= 0
    span = torch.where(flat, torch.ones_like(span), span)
    total_w = weights.sum(-1, keepdim=True)
    total_x = (weights * x).sum(-1, keepdim=True)
    first = (15 / span * (x - low)).round().clamp(0, 15)
    scales = [span / 15]
    minima = [low]
    errors = [(weights * (span / 15 * first + low - x).square()).sum(-1, keepdim=True)]
    for step in range(21):
        levels = ((-1 + 0.1 * step + 15) / span * (x - low)).round().clamp(0, 15)
        sum_l = (weights * levels).sum(-1, keepdim=True)
        sum_l2 = (weights * levels.square()).sum(-1, keepdim=True)
        sum_xl = (weights * levels * x).sum(-1, keepdim=True)
        det = total_w * sum_l2 - sum_l.square()
        safe = torch.where(det > 0, det, torch.ones_like(det))
        scale = (total_w * sum_xl - total_x * sum_l) / safe
        minimum = (sum_l2 * total_x - sum_l * sum_xl) / safe
        positive = minimum > 0
        scale = torch.where(positive, sum_xl / sum_l2.clamp_min(1e-30), scale)
        minimum = torch.where(positive, torch.zeros_like(minimum), minimum)
        err = (weights * (scale * levels + minimum - x).square()).sum(-1, keepdim=True)
        scales.append(scale)
        minima.append(minimum)
        errors.append(torch.where(det > 0, err, torch.full_like(err, torch.inf)))
    chosen = torch.cat(errors, -1).argmin(-1, keepdim=True)
    scale = torch.where(flat, torch.zeros_like(span), torch.cat(scales, -1).gather(-1, chosen))
    minimum = torch.where(flat, -low, -torch.cat(minima, -1).gather(-1, chosen))
    top_scale = scale.amax(1, keepdim=True)
    top_min = minimum.amax(1, keepdim=True)
    scale_codes = torch.where(
        top_scale > 0, (63 / top_scale.clamp_min(1e-30) * scale).round().clamp_max(63), 0
    )
    min_codes = torch.where(
        top_min > 0, (63 / top_min.clamp_min(1e-30) * minimum).round().clamp_max(63), 0
    )
    d = (top_scale / 63).half().float()
    dmin = (top_min / 63).half().float()
    sub_scale = d * scale_codes
    sub_min = dmin * min_codes
    safe_scale = torch.where(sub_scale != 0, sub_scale, torch.ones_like(sub_scale))
    levels = torch.where(
        sub_scale != 0, ((x + sub_min) / safe_scale).round().clamp(0, 15), torch.zeros_like(x)
    )
    return (d * scale_codes * levels - dmin * min_codes).view_as(value)


def _unpack_w1a1(packed_bytes: U8Array, rows: int, cols: int) -> Tensor:
    raw = torch.from_numpy(cast(U8Array, np.array(packed_bytes, copy=True))).view(torch.int32)
    words = raw.reshape(rows, cols // 32)
    shifts = torch.arange(32, dtype=torch.int32)
    bits = ((words.unsqueeze(-1) >> shifts) & 1).reshape(rows, cols)
    signs = torch.where(bits != 0, 1.0, -1.0)
    repacked = ((bits.reshape(rows, cols // 32, 32).to(torch.int32) << shifts).sum(dim=-1)).to(
        torch.int32
    )
    if not torch.equal(repacked, words):
        raise ValueError("FFN 1-bit sign roundtrip mismatch")
    return signs


def _field_int(fields: Mapping[str, _GgufField], key: str) -> int:
    return integer(fields[key].contents())


def _field_float(fields: Mapping[str, _GgufField], key: str) -> float:
    return number(fields[key].contents())


def load_release_bundle(drafter_gguf: Path, target_gguf: Path | None = None) -> ReleaseBundle:
    api = cast(_GgufAPI, gguf)
    with open_gguf(drafter_gguf) as reader:
        w1ax = validate_w1ax_v2_contract(
            reader,
            require_all_wsp_projections=True,
            require_config_hash=False,
            require_tied=False,
        )
        if w1ax.package_kind == "wsp":
            raise ValueError(
                "load_release_bundle requires an uncompressed W1_M drafter GGUF, not a WSP v1 export"
            )
        by_name = {t.name: t for t in reader.tensors}
        fields = reader.fields
        geometry = WspGeometry(
            hidden=_field_int(fields, "dflash.embedding_length"),
            intermediate=_field_int(fields, "dflash.feed_forward_length"),
            heads=_field_int(fields, "dflash.attention.head_count"),
            kv_heads=_field_int(fields, "dflash.attention.head_count_kv"),
            head_dim=_field_int(fields, "dflash.attention.key_length"),
            layers=_field_int(fields, "dflash.block_count"),
            slots=_field_int(fields, "dflash.block_size"),
            taps=len(sequence(fields["dflash.target_layers"].contents())),
            window=_field_int(fields, "dflash.attention.sliding_window"),
            epsilon=_field_float(fields, "dflash.attention.layer_norm_rms_epsilon"),
            theta=_field_float(fields, "dflash.rope.freq_base"),
        )
        mask_token_id = (
            _field_int(fields, "tokenizer.ggml.mask_token_id")
            if "tokenizer.ggml.mask_token_id" in fields
            else DEFAULT_MASK_TOKEN_ID
        )
        gguf_bytes = {t.name: int(t.n_bytes) for t in reader.tensors}

        def decode_f32(name: str, shape: tuple[int, ...]) -> Tensor:
            item = by_name[name]
            if item.tensor_type == api.GGMLQuantizationType.F32:
                raw_u8 = np.array(cast(U8Array, item.data), copy=True)
                tensor = torch.from_numpy(raw_u8).view(torch.float32).reshape(shape)
            else:
                arr = api.dequantize(item.data, item.tensor_type).reshape(shape).astype(np.float32)
                tensor = torch.from_numpy(arr)
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"nonfinite decoded tensor: {name}")
            return tensor

        fc_weight = decode_f32("fc.weight", (geometry.hidden, geometry.hidden * geometry.taps))
        enc_norm = decode_f32("enc.output_norm.weight", (geometry.hidden,))
        out_norm = decode_f32("output_norm.weight", (geometry.hidden,))
        if "token_embd.shortlist" in by_name and "dflash.vocab_shortlist" in fields:
            shortlist_ids = tuple(
                integer(v) for v in sequence(fields["dflash.vocab_shortlist"].contents())
            )
            shortlist_rows = decode_f32(
                "token_embd.shortlist", (len(shortlist_ids), geometry.hidden)
            )
        elif "dflash.vocab_shortlist.derived_type" in fields:
            raise ValueError(
                "derived shortlist drafter carries no embedded vocabulary rows; "
                "pass a full-vocab or stored-shortlist drafter GGUF"
            )
        else:
            head_name = "output.weight" if "output.weight" in by_name else "token_embd.weight"
            head_item = by_name[head_name]
            raw_deq = api.dequantize(head_item.data, head_item.tensor_type).astype(np.float32)
            vocab_rows = raw_deq.size // geometry.hidden
            shortlist_rows = torch.from_numpy(raw_deq.reshape(vocab_rows, geometry.hidden))
            shortlist_ids = tuple(range(vocab_rows))
        shortlist_map = {tid: idx for idx, tid in enumerate(shortlist_ids)}
        attn_layers: list[AttnLayerWeights] = []
        ffn_layers: list[FFNLayerWeights] = []
        for i in range(geometry.layers):
            p = f"blk.{i}."
            attn_layers.append(
                AttnLayerWeights(
                    attn_norm=decode_f32(p + "attn_norm.weight", (geometry.hidden,)),
                    q_norm=decode_f32(p + "attn_q_norm.weight", (geometry.head_dim,)),
                    k_norm=decode_f32(p + "attn_k_norm.weight", (geometry.head_dim,)),
                    ffn_norm=decode_f32(p + "ffn_norm.weight", (geometry.hidden,)),
                    q_weight=decode_f32(
                        p + "attn_q.weight", (geometry.heads * geometry.head_dim, geometry.hidden)
                    ),
                    k_weight=decode_f32(
                        p + "attn_k.weight",
                        (geometry.kv_heads * geometry.head_dim, geometry.hidden),
                    ),
                    v_weight=decode_f32(
                        p + "attn_v.weight",
                        (geometry.kv_heads * geometry.head_dim, geometry.hidden),
                    ),
                    o_weight=decode_f32(
                        p + "attn_output.weight",
                        (geometry.hidden, geometry.heads * geometry.head_dim),
                    ),
                )
            )
            lp = w1ax.layer_params[i]
            ffn_layers.append(
                FFNLayerWeights(
                    gate_signs=_unpack_w1a1(
                        cast(U8Array, by_name[p + "ffn_gate.w1a1_packed"].data),
                        geometry.intermediate,
                        geometry.hidden,
                    ),
                    gate_scale=decode_f32(p + "ffn_gate.w1a1_scale", (geometry.intermediate,)),
                    gate_mid=decode_f32(p + "ffn_gate.w1ax_midpoint", (geometry.intermediate,)),
                    up_signs=_unpack_w1a1(
                        cast(U8Array, by_name[p + "ffn_up.w1a1_packed"].data),
                        geometry.intermediate,
                        geometry.hidden,
                    ),
                    up_scale=decode_f32(p + "ffn_up.w1a1_scale", (geometry.intermediate,)),
                    up_mid=decode_f32(p + "ffn_up.w1ax_midpoint", (geometry.intermediate,)),
                    gu_gain=decode_f32(p + "ffn_gate.w1ax_gain", (geometry.hidden,)),
                    gu_clip=lp.gu_clip,
                    gu_bits=lp.gu_bits,
                    down_signs=_unpack_w1a1(
                        cast(U8Array, by_name[p + "ffn_down.w1a1_packed"].data),
                        geometry.hidden,
                        geometry.intermediate,
                    ),
                    down_scale=decode_f32(p + "ffn_down.w1a1_scale", (geometry.hidden,)),
                    down_mid=decode_f32(p + "ffn_down.w1ax_midpoint", (geometry.hidden,)),
                    down_gain=decode_f32(p + "ffn_down.w1ax_gain", (geometry.intermediate,)),
                    down_clip=lp.down_clip,
                    down_bits=lp.down_bits,
                )
            )
    target_embd_raw: U8Array | None = None
    target_embd_kind: _GgufKind | None = None
    if target_gguf is not None:
        tgt_reader = open_gguf(target_gguf)
        try:
            tgt_matches = [t for t in tgt_reader.tensors if t.name == "token_embd.weight"]
            if not tgt_matches:
                raise ValueError("target GGUF missing token_embd.weight")
            tgt_embd = tgt_matches[0]
            raw_u8 = np.array(cast(U8Array, tgt_embd.data), copy=False).view(np.uint8)
            target_embd_raw = raw_u8.reshape(raw_u8.shape[0], -1)
            target_embd_kind = tgt_embd.tensor_type
        except BaseException:
            tgt_reader.close()
            raise
    ref_digests: dict[str, str] = {
        "fc.weight": tensor_sha256(fc_weight),
        "enc.output_norm.weight": tensor_sha256(enc_norm),
        "output_norm.weight": tensor_sha256(out_norm),
        "token_embd.shortlist": tensor_sha256(shortlist_rows),
    }
    for i in range(geometry.layers):
        al, fl = attn_layers[i], ffn_layers[i]
        ref_digests[f"blk.{i}.attn_norm.weight"] = tensor_sha256(al.attn_norm)
        ref_digests[f"blk.{i}.attn_q_norm.weight"] = tensor_sha256(al.q_norm)
        ref_digests[f"blk.{i}.attn_k_norm.weight"] = tensor_sha256(al.k_norm)
        ref_digests[f"blk.{i}.ffn_norm.weight"] = tensor_sha256(al.ffn_norm)
        ref_digests[f"blk.{i}.attn_q.weight"] = tensor_sha256(al.q_weight)
        ref_digests[f"blk.{i}.attn_k.weight"] = tensor_sha256(al.k_weight)
        ref_digests[f"blk.{i}.attn_v.weight"] = tensor_sha256(al.v_weight)
        ref_digests[f"blk.{i}.attn_output.weight"] = tensor_sha256(al.o_weight)
        ref_digests[f"blk.{i}.ffn_gate.signs"] = tensor_sha256(fl.gate_signs)
        ref_digests[f"blk.{i}.ffn_up.signs"] = tensor_sha256(fl.up_signs)
        ref_digests[f"blk.{i}.ffn_down.signs"] = tensor_sha256(fl.down_signs)
    return ReleaseBundle(
        geometry=geometry,
        fc_weight=fc_weight,
        enc_norm=enc_norm,
        out_norm=out_norm,
        attn_layers=attn_layers,
        ffn_layers=ffn_layers,
        shortlist_ids=shortlist_ids,
        shortlist_rows=shortlist_rows,
        shortlist_map=shortlist_map,
        mask_token_id=mask_token_id,
        target_embd_raw=target_embd_raw,
        target_embd_kind=target_embd_kind,
        gguf_tensor_bytes=gguf_bytes,
        file_bytes=drafter_gguf.stat().st_size,
        reference_digests=ref_digests,
    )


class ReleaseDrafter:
    def __init__(
        self, bundle: ReleaseBundle, device: torch.device, simulate_q8_1: bool = False
    ) -> None:
        self.bundle = bundle
        self.cfg = bundle.geometry
        self.device = device
        self.simulate_q8_1 = simulate_q8_1
        self.fc_weight = bundle.fc_weight.to(device)
        self.enc_norm = bundle.enc_norm.to(device)
        self.out_norm = bundle.out_norm.to(device)
        self.shortlist_ids = bundle.shortlist_ids
        self.shortlist_map = dict(bundle.shortlist_map)
        self.shortlist_rows = bundle.shortlist_rows.to(device)
        self.scoring_rows = self.shortlist_rows
        self.active_shortlist_indices: Tensor | None = None
        self.attn_layers: list[AttnLayerWeights] = []
        self.ffn_layers: list[FFNLayerWeights] = []
        for al, fl in zip(bundle.attn_layers, bundle.ffn_layers, strict=True):
            self.attn_layers.append(
                AttnLayerWeights(
                    attn_norm=al.attn_norm.to(device),
                    q_norm=al.q_norm.to(device),
                    k_norm=al.k_norm.to(device),
                    ffn_norm=al.ffn_norm.to(device),
                    q_weight=al.q_weight.to(device),
                    k_weight=al.k_weight.to(device),
                    v_weight=al.v_weight.to(device),
                    o_weight=al.o_weight.to(device),
                )
            )
            self.ffn_layers.append(
                FFNLayerWeights(
                    gate_signs=fl.gate_signs.to(device),
                    gate_scale=fl.gate_scale.to(device),
                    gate_mid=fl.gate_mid.to(device),
                    up_signs=fl.up_signs.to(device),
                    up_scale=fl.up_scale.to(device),
                    up_mid=fl.up_mid.to(device),
                    gu_gain=fl.gu_gain.to(device),
                    gu_clip=fl.gu_clip,
                    gu_bits=fl.gu_bits,
                    down_signs=fl.down_signs.to(device),
                    down_scale=fl.down_scale.to(device),
                    down_mid=fl.down_mid.to(device),
                    down_gain=fl.down_gain.to(device),
                    down_clip=fl.down_clip,
                    down_bits=fl.down_bits,
                )
            )
        self._missing_row_cache: dict[int, Tensor] = {}
        self._mask_row: Tensor | None = None

    @property
    def mask_row(self) -> Tensor:
        if self._mask_row is None:
            idx = self.shortlist_map.get(self.bundle.mask_token_id)
            self._mask_row = (
                self.shortlist_rows[idx]
                if idx is not None
                else self.get_missing_row(self.bundle.mask_token_id)
            )
        return self._mask_row

    def _decode_target_rows(self, token_ids: Sequence[int]) -> Tensor:
        if not token_ids:
            return torch.empty((0, self.cfg.hidden), dtype=torch.float32, device=self.device)
        if self.bundle.target_embd_raw is None or self.bundle.target_embd_kind is None:
            raise ValueError("target_gguf required for non-shortlist token embedding")
        api = cast(_GgufAPI, gguf)
        raw_bytes = np.ascontiguousarray(self.bundle.target_embd_raw[list(token_ids)])
        deq = (
            api.dequantize(raw_bytes, self.bundle.target_embd_kind)
            .reshape(len(token_ids), self.cfg.hidden)
            .astype(np.float32)
        )
        rows = torch.from_numpy(deq).to(self.device)
        return _q4_k_round(rows) if self.bundle.target_embd_kind.name == "Q6_K" else rows

    def get_missing_row(self, tid: int) -> Tensor:
        cached = self._missing_row_cache.get(tid)
        if cached is not None:
            return cached
        row = self._decode_target_rows([tid])[0]
        self._missing_row_cache[tid] = row
        return row

    def prefetch_missing_rows(self, token_ids: set[int]) -> None:
        needed = sorted(
            tid
            for tid in token_ids
            if tid not in self.shortlist_map and tid not in self._missing_row_cache
        )
        if not needed:
            return
        rows = self._decode_target_rows(needed)
        for idx, tid in enumerate(needed):
            self._missing_row_cache[tid] = rows[idx]

    def linear(self, x: Tensor, weight: Tensor) -> Tensor:
        return F.linear(q8_1_quantize(x) if self.simulate_q8_1 else x, weight)

    def _w1m_proj(
        self,
        x: Tensor,
        signs: Tensor,
        scale: Tensor,
        mid: Tensor,
        gain: Tensor,
        clip: float,
        bits: int,
    ) -> Tensor:
        gained = x.float() * gain
        maximum = (1 << (bits - 1)) - 1
        codes = (gained.clamp(-clip, clip) * (maximum / clip)).round().clamp(-maximum, maximum)
        step = clip / maximum
        return F.linear(codes, signs) * scale.clamp_min(0.0) * step + (
            codes.sum(-1, keepdim=True) * step * mid
        )

    def ffn(self, x: Tensor, fl: FFNLayerWeights) -> Tensor:
        gate = self._w1m_proj(
            x, fl.gate_signs, fl.gate_scale, fl.gate_mid, fl.gu_gain, fl.gu_clip, fl.gu_bits
        )
        up = self._w1m_proj(
            x, fl.up_signs, fl.up_scale, fl.up_mid, fl.gu_gain, fl.gu_clip, fl.gu_bits
        )
        return self._w1m_proj(
            F.silu(gate) * up,
            fl.down_signs,
            fl.down_scale,
            fl.down_mid,
            fl.down_gain,
            fl.down_clip,
            fl.down_bits,
        )

    def embed_tokens(self, token_ids: Sequence[int]) -> Tensor:
        return torch.stack(
            [
                self.shortlist_rows[idx]
                if (idx := self.shortlist_map.get(tid)) is not None
                else self.get_missing_row(tid)
                for tid in token_ids
            ],
            dim=0,
        )

    def encode(self, features: Tensor, count: int, fused: bool) -> Tensor:
        vals = features[:count].to(self.device, dtype=torch.float32)
        if not fused:
            vals = self.linear(vals, self.fc_weight)
        return rms(vals, self.enc_norm, self.cfg.epsilon)

    def layer_context(self, encoded: Tensor, al: AttnLayerWeights) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        positions = torch.arange(encoded.shape[0], device=self.device)
        k = self.linear(encoded, al.k_weight).view(-1, cfg.kv_heads, cfg.head_dim)
        v = self.linear(encoded, al.v_weight).view(-1, cfg.kv_heads, cfg.head_dim)
        return (
            cache_storage(rope(rms(k, al.k_norm, cfg.epsilon), positions, cfg.theta)),
            cache_storage(v),
        )

    def compute_contexts(self, encoded: Tensor) -> list[tuple[Tensor, Tensor]]:
        return [self.layer_context(encoded, al) for al in self.attn_layers]

    def attention_step(
        self,
        ctx_k: Tensor,
        ctx_v: Tensor,
        state: Tensor,
        anchors: Sequence[int],
        al: AttnLayerWeights,
        final: bool,
        slots: int = 4,
    ) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        anchor_list: list[int] = [int(a) for a in anchors]
        count = len(anchor_list)
        last = max(anchor_list)
        starts = torch.tensor(anchor_list, device=self.device)
        offsets = torch.arange(slots, device=self.device)
        positions = starts[:, None] + offsets[None, :]
        context_positions = torch.arange(last, device=self.device)
        visible = context_positions[None, None, :] < starts[:, None, None]
        local = visible & (
            (positions[:, :, None] - context_positions[None, None, :]).abs() < cfg.window
        )
        slot_local = (offsets[:, None] - offsets[None, :]).abs() < cfg.window
        groups = cfg.heads // cfg.kv_heads
        heads = cfg.kv_heads
        flat = positions.reshape(-1)
        scale = math.sqrt(cfg.head_dim)
        norm = rms(state, al.attn_norm, cfg.epsilon)
        q = rope(
            rms(
                self.linear(norm, al.q_weight).view(-1, cfg.heads, cfg.head_dim),
                al.q_norm,
                cfg.epsilon,
            ),
            flat,
            cfg.theta,
        )
        k = cache_storage(
            rope(
                rms(
                    self.linear(norm, al.k_weight).view(-1, heads, cfg.head_dim),
                    al.k_norm,
                    cfg.epsilon,
                ),
                flat,
                cfg.theta,
            )
        )
        v = cache_storage(self.linear(norm, al.v_weight).view(-1, heads, cfg.head_dim))
        q_g = (
            q.view(count, slots, heads, groups, cfg.head_dim)
            .permute(2, 0, 3, 1, 4)
            .reshape(heads, count, groups * slots, cfg.head_dim)
        )
        ctx_scores = torch.matmul(
            q_g.view(heads, count * groups * slots, cfg.head_dim), ctx_k[:last].permute(1, 2, 0)
        ).view(heads, count, groups, slots, last)
        ctx_scores.div_(scale).masked_fill_(
            ~(visible if final else local)[None, :, None], -torch.inf
        )
        slot_scores = torch.matmul(
            q_g, k.view(count, slots, heads, cfg.head_dim).permute(2, 0, 3, 1)
        ).view(heads, count, groups, slots, slots)
        slot_scores.div_(scale)
        if not final:
            slot_scores.masked_fill_(~slot_local, -torch.inf)
        weights = F.softmax(torch.cat((ctx_scores, slot_scores), -1), -1)
        ctx_w, slot_w = weights.split_with_sizes([last, slots], -1)
        attended = torch.matmul(
            ctx_w.view(heads, count * groups * slots, last), ctx_v[:last].permute(1, 0, 2)
        ).view(heads, count, groups, slots, cfg.head_dim) + torch.matmul(
            slot_w.view(heads, count, groups * slots, slots),
            v.view(count, slots, heads, cfg.head_dim).permute(2, 0, 1, 3),
        ).view(heads, count, groups, slots, cfg.head_dim)
        return norm, attended.permute(1, 3, 0, 2, 4).reshape(count * slots, -1)

    def group_hidden(
        self,
        contexts: Sequence[tuple[Tensor, Tensor]],
        tokens: Sequence[int],
        anchors: Sequence[int],
        slots: int = 4,
    ) -> Tensor:
        with torch.inference_mode():
            cfg = self.cfg
            count = len(anchors)
            state = self.mask_row[None, None, :].expand(count, slots, cfg.hidden).clone()
            state[:, 0, :] = self.embed_tokens([tokens[a] for a in anchors])
            state = state.reshape(count * slots, cfg.hidden)
            for idx, (al, fl) in enumerate(zip(self.attn_layers, self.ffn_layers, strict=True)):
                _, attended = self.attention_step(
                    contexts[idx][0],
                    contexts[idx][1],
                    state,
                    anchors,
                    al,
                    idx == cfg.layers - 1,
                    slots,
                )
                residual = state + self.linear(attended, al.o_weight)
                state = residual + self.ffn(rms(residual, al.ffn_norm, cfg.epsilon), fl)
            return rms(state, self.out_norm, cfg.epsilon).view(count, slots, cfg.hidden)


def _segments(anchors: Sequence[int]) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    for anchor in sorted(set(anchors)):
        if result and result[-1][1] == anchor - 1:
            result[-1] = (result[-1][0], anchor)
        else:
            result.append((anchor, anchor))
    return result


def _extract_windows(metadata: Record) -> dict[int, tuple[int, ...]]:
    tokens = [integer(v) for v in sequence(metadata["input_tokens"])]
    positions = [integer(v) for v in sequence(metadata["logit_positions"])]
    labels = [integer(v) for v in sequence(metadata["greedy_ids"])]
    eog = {integer(v) for v in sequence(metadata["eog_ids"])}
    policy = string(metadata.get("window_policy", "full15"))
    mapping = dict(zip(positions, labels, strict=True))
    windows: dict[int, tuple[int, ...]] = {}
    if "supervised_spans" in metadata:
        for raw_span in sequence(metadata["supervised_spans"]):
            span = sequence(raw_span)
            first, last = integer(span[0]), integer(span[1])
            follows = [
                mapping[pos] == tokens[pos + 1] and mapping[pos] not in eog
                for pos in range(first, last)
            ]
            for anchor in range(first, last + 1):
                end = anchor
                while end - anchor < 14 and end < last and follows[end - first]:
                    end += 1
                chain = tuple(mapping[pos] for pos in range(anchor, end + 1))
                if len(chain) == 15 or policy == "up-to-15":
                    windows[anchor] = chain
        return windows
    prompt_tokens = integer(metadata["prompt_tokens"])
    stop = next(
        (idx for idx in range(prompt_tokens, len(tokens)) if tokens[idx] in eog), len(tokens)
    )
    for anchor in positions:
        if anchor < max(0, prompt_tokens - 1) or anchor >= stop:
            continue
        chain_list: list[int] = []
        for offset in range(15):
            pos = anchor + offset
            if pos >= stop or pos not in mapping:
                break
            chain_list.append(mapping[pos])
        if len(chain_list) == 15 or (policy == "up-to-15" and chain_list):
            windows[anchor] = tuple(chain_list)
    return windows


def expand_capture_paths(paths: Sequence[Path]) -> list[Path]:
    resolved: list[Path] = []
    for path in paths:
        if path.is_file() and path.suffix == ".json":
            data = read_json(path)
            if "probe" in data:
                corpus_base = Path(string(data["corpus_path"])).parent
                for entry_raw in sequence(data["probe"]):
                    meta_ref = record(record(record(entry_raw)["record"])["metadata"])
                    meta_path = Path(string(meta_ref["path"]))
                    resolved.append(
                        meta_path if meta_path.is_absolute() else corpus_base / meta_path
                    )
                continue
        resolved.append(path)
    return resolved


def _read_feature_array(path: Path, n: int, hidden: int, is_f16: bool) -> Tensor:
    raw_bytes = path.read_bytes()
    expected = n * hidden * (2 if is_f16 else 4)
    if len(raw_bytes) != expected:
        raise ValueError(f"feature size mismatch for {path.name}")
    arr: F16Array | F32Array = (
        cast(F16Array, np.frombuffer(raw_bytes, dtype=np.float16).reshape(n, hidden).copy())
        if is_f16
        else cast(F32Array, np.frombuffer(raw_bytes, dtype=np.float32).reshape(n, hidden).copy())
    )
    return torch.from_numpy(arr)


def load_wsp_capture(path: Path, hidden: int = 2560) -> WspCapture:
    if path.is_dir():
        meta_path = (
            path / "fused-metadata.json"
            if (path / "fused-metadata.json").is_file()
            else path / "training-metadata.json"
        )
        base_dir = path
    else:
        meta_path, base_dir = path, path.parent
    metadata = read_json(meta_path)
    if metadata.get("target_sha256") == isolation.TARGET or "screen_sha256" in metadata:
        isolation.Clearance().capture(metadata, meta_path.parent)
    tokens = tuple(integer(v) for v in sequence(metadata["input_tokens"]))
    n = len(tokens)
    dtype_name = string(metadata.get("feature_dtype", "float32"))
    if dtype_name not in ("float16", "float32"):
        raise ValueError(f"unsupported feature_dtype: {dtype_name}")
    is_f16 = dtype_name == "float16"
    suffix = "f16" if is_f16 else "f32"
    if string(metadata["feature_semantics"]) == "fused_pre_encoder_norm_v1":
        features = _read_feature_array(base_dir / f"fused.{suffix}", n, hidden, is_f16)
        fused = True
    else:
        taps = [integer(v) for v in sequence(metadata["taps"])]
        tap_tensors = [
            _read_feature_array(base_dir / f"layer-{tap}.{suffix}", n, hidden, is_f16)
            for tap in taps
        ]
        features = torch.stack(tap_tensors, dim=1).contiguous().view(n, len(taps) * hidden)
        fused = False
    if not bool(torch.isfinite(features).all()):
        raise ValueError(f"nonfinite capture features: {meta_path}")
    windows = _extract_windows(metadata)
    anchors = tuple(
        anchor
        for first, last in _segments(tuple(windows))
        for anchor in range(first + 1, last + 1)
        if windows[anchor]
    )
    return WspCapture(
        tokens=tokens, features=features, anchors=anchors, labels_by_anchor=windows, fused=fused
    )


def collect_hessians(
    bundle: ReleaseBundle,
    captures: Sequence[Path],
    device: torch.device,
    max_tokens_per_capture: int = 384,
) -> tuple[dict[str, Tensor], Record]:
    with torch.inference_mode():
        t0 = now()
        hidden, taps = bundle.geometry.hidden, bundle.geometry.taps
        w_fc = bundle.fc_weight.to(device)
        tap_h = [
            torch.zeros((hidden, hidden), dtype=torch.float64, device=device) for _ in range(taps)
        ]
        tap_out_sq = torch.zeros((taps,), dtype=torch.float64, device=device)
        tap_n = 0
        for cap_path in expand_capture_paths(captures):
            cap = load_wsp_capture(cap_path, hidden=hidden)
            if cap.fused:
                raise ValueError("FC Hessian collection requires raw multi-tap captures")
            step = max(1, cap.features.shape[0] // max_tokens_per_capture)
            feat = cap.features[::step][:max_tokens_per_capture].to(device, dtype=torch.float32)
            for t in range(taps):
                xt = feat[:, t * hidden : (t + 1) * hidden]
                tap_h[t].add_((xt.T @ xt).to(torch.float64))
                wt = w_fc[:, t * hidden : (t + 1) * hidden]
                tap_out_sq[t] += F.linear(xt, wt).square().sum().to(torch.float64)
            tap_n += int(feat.shape[0])
        out_tensors = {
            f"fc_tap.{t}": (tap_h[t] / max(1, tap_n)).to(torch.float32).cpu() for t in range(taps)
        }
        energy = tap_out_sq / tap_out_sq.sum().clamp_min(1e-12)
        meta: Record = {
            "elapsed_s": round(now() - t0, 2),
            "fc_samples": tap_n,
            "fc_tap_output_energy_share": [round(float(energy[t].item()), 4) for t in range(taps)],
        }
        return out_tensors, meta


def collect_activations(
    bundle: ReleaseBundle,
    fused_captures: Sequence[Path],
    raw_captures: Sequence[Path],
    device: torch.device,
    simulate_q8_1: bool = True,
    slots: int = 4,
) -> tuple[dict[str, Tensor], Record]:
    with torch.inference_mode():
        drafter = ReleaseDrafter(bundle, device, simulate_q8_1=simulate_q8_1)
        cfg = bundle.geometry
        acc_sq: dict[str, Tensor] = {}
        acc_absmax: dict[str, Tensor] = {}
        acc_x4: dict[str, Tensor] = {}
        acc_n: dict[str, int] = {}

        def update(key: str, x: Tensor) -> None:
            xf = x.detach().float().reshape(-1, x.shape[-1])
            sq, x4, mx = (
                xf.square().sum(dim=0).cpu(),
                xf.pow(4).sum(dim=0).cpu(),
                xf.abs().amax(dim=0).cpu(),
            )
            if key not in acc_sq:
                acc_sq[key], acc_x4[key], acc_absmax[key], acc_n[key] = sq, x4, mx, int(xf.shape[0])
            else:
                acc_sq[key] += sq
                acc_x4[key] += x4
                acc_absmax[key] = torch.maximum(acc_absmax[key], mx)
                acc_n[key] += int(xf.shape[0])

        for cap_path in expand_capture_paths(fused_captures):
            cap = load_wsp_capture(cap_path, hidden=cfg.hidden)
            if not cap.anchors:
                continue
            step = max(1, len(cap.anchors) // 48)
            sub_anchors = list(cap.anchors[::step][:48])
            drafter.prefetch_missing_rows(set(cap.tokens[: max(sub_anchors) + 1]))
            encoded = drafter.encode(cap.features, max(sub_anchors), fused=cap.fused)
            update("enc_norm_out", encoded)
            contexts = drafter.compute_contexts(encoded)
            for start in range(0, len(sub_anchors), 32):
                chunk_a = sub_anchors[start : start + 32]
                count = len(chunk_a)
                state = drafter.mask_row[None, None, :].expand(count, slots, cfg.hidden).clone()
                state[:, 0, :] = drafter.embed_tokens([cap.tokens[a] for a in chunk_a])
                state = state.reshape(count * slots, cfg.hidden)
                for idx, (al, fl) in enumerate(
                    zip(drafter.attn_layers, drafter.ffn_layers, strict=True)
                ):
                    norm, attended = drafter.attention_step(
                        contexts[idx][0],
                        contexts[idx][1],
                        state,
                        chunk_a,
                        al,
                        idx == cfg.layers - 1,
                        slots,
                    )
                    update(f"blk.{idx}.attn_qkv_in", norm)
                    update(f"blk.{idx}.attn_o_in", attended)
                    residual = state + drafter.linear(attended, al.o_weight)
                    state = residual + drafter.ffn(rms(residual, al.ffn_norm, cfg.epsilon), fl)
                update(
                    "vocab_in",
                    rms(state, drafter.out_norm, cfg.epsilon).view(count, slots, cfg.hidden)[
                        :, 1:, :
                    ],
                )
        for cap_path in expand_capture_paths(raw_captures):
            cap = load_wsp_capture(cap_path, hidden=cfg.hidden)
            step = max(1, cap.features.shape[0] // 256)
            update("fc_in", cap.features[::step][:256].to(device, dtype=torch.float32))
        act_tensors: dict[str, Tensor] = {}
        act_summary: Record = {}
        for key in sorted(acc_sq):
            n = acc_n[key]
            e_x2, e_x4 = acc_sq[key] / max(1, n), acc_x4[key] / max(1, n)
            rms_ch = e_x2.sqrt()
            kurt = e_x4 / e_x2.square().clamp_min(1e-12)
            med_rms, max_rms = float(rms_ch.median().item()), float(rms_ch.max().item())
            top_vals, top_idx = torch.topk(rms_ch, min(10, rms_ch.numel()))
            act_tensors[f"{key}__diag_x2"] = e_x2
            act_tensors[f"{key}__absmax"] = acc_absmax[key]
            act_summary[key] = {
                "samples": n,
                "dim": int(e_x2.numel()),
                "median_ch_rms": round(med_rms, 5),
                "max_ch_rms": round(max_rms, 5),
                "max_to_median_rms_ratio": round(max_rms / max(1e-9, med_rms), 2),
                "median_kurtosis": round(float(kurt.median().item()), 2),
                "max_kurtosis": round(float(kurt.max().item()), 2),
                "top10_ch_idx": [int(top_idx[j].item()) for j in range(top_idx.numel())],
                "top10_ch_rms": [
                    round(float(top_vals[j].item()), 4) for j in range(top_vals.numel())
                ],
            }
        if "enc_norm_out__diag_x2" in act_tensors:
            enc_x2 = act_tensors["enc_norm_out__diag_x2"]
            for i in range(cfg.layers):
                qkv_key = f"blk.{i}.attn_qkv_in__diag_x2"
                if qkv_key in act_tensors:
                    act_tensors[f"blk.{i}.attn_kv_combined__diag_x2"] = (
                        0.7 * enc_x2 + 0.3 * act_tensors[qkv_key]
                    )
        del drafter
        gc.collect()
        return act_tensors, act_summary


def fit_group_params_int(
    w_blk: Tensor, bits: int, imp_blk: Tensor, n_iters: int = 6
) -> tuple[Tensor, Tensor]:
    qmax = (1 << bits) - 1
    lo_raw, hi_raw = w_blk.amin(dim=-1, keepdim=True), w_blk.amax(dim=-1, keepdim=True)
    imp = imp_blk.clamp_min(1e-8)[None, :]
    imp_sum = imp.sum(-1, keepdim=True)
    best_err = torch.full((w_blk.shape[0], 1), torch.inf, device=w_blk.device)
    best_lo, best_sc = lo_raw.clone(), ((hi_raw - lo_raw) / qmax).clamp_min(1e-8)
    mid_raw, half_raw = 0.5 * (lo_raw + hi_raw), 0.5 * (hi_raw - lo_raw)
    w_mean = (w_blk * imp).sum(-1, keepdim=True) / imp_sum
    w_std = (
        (((w_blk - w_mean).square() * imp).sum(-1, keepdim=True) / imp_sum).sqrt().clamp_min(1e-7)
    )
    inits = (
        (lo_raw, hi_raw),
        (mid_raw - 0.9 * half_raw, mid_raw + 0.9 * half_raw),
        (mid_raw - 0.8 * half_raw, mid_raw + 0.8 * half_raw),
        (mid_raw - 0.7 * half_raw, mid_raw + 0.7 * half_raw),
        (mid_raw - 0.6 * half_raw, mid_raw + 0.6 * half_raw),
        (w_mean - 2.4 * w_std, w_mean + 2.4 * w_std),
        (w_mean - 1.9 * w_std, w_mean + 1.9 * w_std),
        (w_mean - 1.5 * w_std, w_mean + 1.5 * w_std),
    )
    w_imp = (w_blk * imp).sum(-1, keepdim=True)
    for lo_init, hi_init in inits:
        sc, lo = ((hi_init - lo_init) / qmax).clamp_min(1e-8), lo_init
        for _ in range(n_iters):
            q = ((w_blk - lo) / sc).round().clamp(0, qmax)
            q_imp = (q * imp).sum(-1, keepdim=True)
            q2_imp = (q.square() * imp).sum(-1, keepdim=True)
            wq_imp = (w_blk * q * imp).sum(-1, keepdim=True)
            det = imp_sum * q2_imp - q_imp.square()
            safe = torch.where(det > 1e-12, det, torch.ones_like(det))
            sc = torch.where(det > 1e-12, (imp_sum * wq_imp - q_imp * w_imp) / safe, sc).clamp_min(
                1e-8
            )
            lo = torch.where(det > 1e-12, (q2_imp * w_imp - q_imp * wq_imp) / safe, lo)
        sc_h, lo_h = sc.half().float().clamp_min(1e-8), lo.half().float()
        rec = ((w_blk - lo_h) / sc_h).round().clamp(0, qmax) * sc_h + lo_h
        err = (imp * (rec - w_blk).square()).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_lo, best_sc = torch.where(better, lo_h, best_lo), torch.where(better, sc_h, best_sc)
    return best_sc, best_lo


def fit_group_params_binary(
    w_blk: Tensor, imp_blk: Tensor, n_iters: int = 6
) -> tuple[Tensor, Tensor]:
    imp = imp_blk.clamp_min(1e-8)[None, :]
    imp_sum = imp.sum(-1, keepdim=True)
    mid = (w_blk * imp).sum(-1, keepdim=True) / imp_sum
    c = w_blk - mid
    s = torch.where(c >= 0, 1.0, -1.0)
    sc = (c.abs() * imp).sum(-1, keepdim=True) / imp_sum
    for _ in range(n_iters):
        s_imp, w_imp = (s * imp).sum(-1, keepdim=True), (w_blk * imp).sum(-1, keepdim=True)
        ws_imp = (w_blk * s * imp).sum(-1, keepdim=True)
        det = imp_sum * imp_sum - s_imp.square()
        safe = torch.where(det > 1e-12, det, torch.ones_like(det))
        new_sc = torch.where(det > 1e-12, (imp_sum * ws_imp - s_imp * w_imp) / safe, sc).clamp_min(
            0.0
        )
        new_mid = torch.where(det > 1e-12, (imp_sum * w_imp - s_imp * ws_imp) / safe, mid)
        s = torch.where(w_blk >= new_mid, 1.0, -1.0)
        sc, mid = new_sc, new_mid
    return sc.half().float().clamp_min(0.0), mid.half().float()


def fit_group_params_two_plane(
    w_blk: Tensor, imp_blk: Tensor, n_iters: int = 6
) -> tuple[Tensor, Tensor, Tensor]:
    imp = imp_blk.clamp_min(1e-8)[None, :]
    imp_sum = imp.sum(-1, keepdim=True)
    sc2, lo2 = fit_group_params_int(w_blk, 2, imp_blk, n_iters=4)
    a1, a2, md = sc2.clone(), 0.5 * sc2, lo2 + 1.5 * sc2
    best_err = torch.full((w_blk.shape[0], 1), torch.inf, device=w_blk.device)
    best_a1, best_a2, best_md = a1.clone(), a2.clone(), md.clone()
    r1 = w_blk - (w_blk * imp).sum(-1, keepdim=True) / imp_sum
    s1_g = torch.where(r1 >= 0, 1.0, -1.0)
    a1_g = ((r1 * s1_g * imp).sum(-1, keepdim=True) / imp_sum).clamp_min(1e-7)
    r2 = r1 - a1_g * s1_g
    s2_g = torch.where(r2 >= 0, 1.0, -1.0)
    a2_g = ((r2 * s2_g * imp).sum(-1, keepdim=True) / imp_sum).clamp_min(1e-7)
    md_g = ((w_blk - a1_g * s1_g - a2_g * s2_g) * imp).sum(-1, keepdim=True) / imp_sum
    lut1_vals: tuple[float, ...] = (-1.0, -1.0, 1.0, 1.0)
    lut2_vals: tuple[float, ...] = (-1.0, 1.0, -1.0, 1.0)
    lut_s1 = torch.tensor(lut1_vals, device=w_blk.device)
    lut_s2 = torch.tensor(lut2_vals, device=w_blk.device)
    eye3 = torch.eye(3, device=w_blk.device, dtype=torch.float32)[None, :, :] * 1e-6
    for a1_c, a2_c, md_c in ((a1, a2, md), (a1_g, a2_g, md_g)):
        ca1, ca2, cmd = a1_c.clone(), a2_c.clone(), md_c.clone()
        for _ in range(n_iters):
            lv = torch.stack(
                [cmd - ca1 - ca2, cmd - ca1 + ca2, cmd + ca1 - ca2, cmd + ca1 + ca2], dim=-1
            )
            best_k = (w_blk[:, :, None] - lv).abs().argmin(dim=-1)
            s1, s2 = lut_s1[best_k], lut_s2[best_k]
            w0 = imp_sum.squeeze(-1).expand(w_blk.shape[0])
            ws1, ws2, ws12 = (imp * s1).sum(-1), (imp * s2).sum(-1), (imp * s1 * s2).sum(-1)
            mat_a = (
                torch.stack(
                    [
                        torch.stack([w0, ws1, ws2], dim=-1),
                        torch.stack([ws1, w0, ws12], dim=-1),
                        torch.stack([ws2, ws12, w0], dim=-1),
                    ],
                    dim=-2,
                )
                + eye3 * w0[:, None, None]
            )
            rhs = torch.stack(
                [(imp * w_blk).sum(-1), (imp * w_blk * s1).sum(-1), (imp * w_blk * s2).sum(-1)],
                dim=-1,
            ).unsqueeze(-1)
            sol = _solve(mat_a, rhs).squeeze(-1)
            cmd = sol[:, 0:1]
            abs1, abs2 = sol[:, 1:2].abs(), sol[:, 2:3].abs()
            ca1, ca2 = torch.maximum(abs1, abs2), torch.minimum(abs1, abs2)
        a1_h, a2_h, md_h = (
            ca1.half().float().clamp_min(0.0),
            ca2.half().float().clamp_min(0.0),
            cmd.half().float(),
        )
        lv_h = torch.stack(
            [md_h - a1_h - a2_h, md_h - a1_h + a2_h, md_h + a1_h - a2_h, md_h + a1_h + a2_h], dim=-1
        )
        err = (imp * (w_blk[:, :, None] - lv_h).abs().amin(dim=-1).square()).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_a1 = torch.where(better, a1_h, best_a1)
        best_a2 = torch.where(better, a2_h, best_a2)
        best_md = torch.where(better, md_h, best_md)
    return best_a1, best_a2, best_md


def gptq_quantize_matrix(
    weight: Tensor,
    hessian: Tensor,
    fmt: str,
    group_size: int = 128,
    bits: int = 2,
    damp_frac: float = 0.03,
    outlier_cols: Sequence[int] | None = None,
    schur_eta: float = 0.0,
    use_gptq: bool = True,
) -> tuple[Record, dict[str, Tensor], Tensor]:
    with torch.inference_mode():
        device = weight.device
        rows, cols = weight.shape
        gs = cols if group_size <= 0 else group_size
        if cols % gs != 0:
            raise ValueError("weight width not divisible by group_size")
        w_orig = weight.detach().float()
        h_full = hessian.to(device=device, dtype=torch.float64)
        diag_orig = torch.diag(h_full).clamp_min(0.0)
        out_set = sorted({int(c) for c in (outlier_cols or ()) if 0 <= int(c) < cols})
        out_mask = torch.zeros((cols,), dtype=torch.bool, device=device)
        if out_set:
            out_mask[out_set] = True
        w_work, h_work = w_orig.clone(), h_full.clone()
        if out_set:
            w_work[:, out_mask] = 0.0
            h_work[out_mask, :] = 0.0
            h_work[:, out_mask] = 0.0
        dead = torch.diag(h_work) <= 1e-12
        h_work[dead, dead] = 1.0
        w_work[:, dead] = 0.0
        mean_diag = float(torch.diag(h_work)[~dead].mean().item()) if bool((~dead).any()) else 1.0
        hinv: Tensor | None = None
        diag_idx = torch.arange(cols, device=device)
        for mult in (1.0, 2.0, 5.0, 10.0, 50.0):
            h_d = h_work.clone()
            h_d[diag_idx, diag_idx] += max(1e-6, damp_frac * mult * mean_diag)
            try:
                hinv = _cholesky(torch.cholesky_inverse(_cholesky(h_d)), upper=True).to(
                    torch.float32
                )
                break
            except RuntimeError:
                continue
        if hinv is None:
            raise RuntimeError("Cholesky failed even with heavy damping")
        imp_all = diag_orig.to(torch.float32).clamp_min(1e-8)
        if out_set:
            imp_all = imp_all.clone()
            imp_all[out_mask] = 1e-8
        n_groups = cols // gs
        rec_quant = torch.empty((rows, cols), dtype=torch.float32, device=device)
        all_s = torch.empty((rows, cols), dtype=torch.float32, device=device)
        all_s2 = torch.empty((rows, cols), dtype=torch.float32, device=device)
        all_codes = torch.empty((rows, cols), dtype=torch.uint8, device="cpu")
        all_p0 = torch.empty((rows, n_groups), dtype=torch.float16, device="cpu")
        all_p1 = torch.empty((rows, n_groups), dtype=torch.float16, device="cpu")
        all_p2 = torch.empty((rows, n_groups), dtype=torch.float16, device="cpu")
        qmax = (1 << bits) - 1
        lut1_vals: tuple[float, ...] = (-1.0, -1.0, 1.0, 1.0)
        lut2_vals: tuple[float, ...] = (-1.0, 1.0, -1.0, 1.0)
        lut_s1 = torch.tensor(lut1_vals, device=device)
        lut_s2 = torch.tensor(lut2_vals, device=device)
        for g_idx in range(n_groups):
            i1, i2 = g_idx * gs, (g_idx + 1) * gs
            w_blk, imp_blk, hinv_blk = w_work[:, i1:i2].clone(), imp_all[i1:i2], hinv[i1:i2, i1:i2]
            err_blk = torch.zeros_like(w_blk)
            if fmt == "binary_affine":
                sc, md = fit_group_params_binary(w_blk, imp_blk, n_iters=4)
                all_p0[:, g_idx], all_p1[:, g_idx] = (
                    sc.squeeze(-1).half().cpu(),
                    md.squeeze(-1).half().cpu(),
                )
                for j in range(gs):
                    col_g, wj = i1 + j, w_blk[:, j]
                    if bool(out_mask[col_g].item()):
                        sj, qj, ej = torch.ones_like(wj), sc[:, 0] + md[:, 0], torch.zeros_like(wj)
                    else:
                        sj = torch.where(wj >= md[:, 0], 1.0, -1.0)
                        qj = sj * sc[:, 0] + md[:, 0]
                        ej = (wj - qj) / hinv_blk[j, j].clamp_min(1e-8)
                    all_s[:, col_g], rec_quant[:, col_g], err_blk[:, j] = sj, qj, ej
                    if use_gptq and j + 1 < gs:
                        w_blk[:, j + 1 :] -= ej[:, None] * hinv_blk[j, j + 1 :][None, :]
            elif fmt == "two_plane":
                a1, a2, md = fit_group_params_two_plane(w_blk, imp_blk, n_iters=6)
                all_p0[:, g_idx] = a1.squeeze(-1).half().cpu()
                all_p1[:, g_idx] = a2.squeeze(-1).half().cpu()
                all_p2[:, g_idx] = md.squeeze(-1).half().cpu()
                levels = torch.stack(
                    [
                        md[:, 0] - a1[:, 0] - a2[:, 0],
                        md[:, 0] - a1[:, 0] + a2[:, 0],
                        md[:, 0] + a1[:, 0] - a2[:, 0],
                        md[:, 0] + a1[:, 0] + a2[:, 0],
                    ],
                    dim=-1,
                )
                for j in range(gs):
                    col_g, wj = i1 + j, w_blk[:, j]
                    if bool(out_mask[col_g].item()):
                        best_k = torch.zeros((rows,), dtype=torch.long, device=device)
                        qj, ej = levels[:, 0], torch.zeros_like(wj)
                    else:
                        best_k = (levels - wj[:, None]).abs().argmin(dim=-1)
                        qj = levels.gather(1, best_k[:, None]).squeeze(1)
                        ej = (wj - qj) / hinv_blk[j, j].clamp_min(1e-8)
                    all_s[:, col_g], all_s2[:, col_g] = lut_s1[best_k], lut_s2[best_k]
                    rec_quant[:, col_g], err_blk[:, j] = qj, ej
                    if use_gptq and j + 1 < gs:
                        w_blk[:, j + 1 :] -= ej[:, None] * hinv_blk[j, j + 1 :][None, :]
            elif fmt == "int_group":
                sc, zr = fit_group_params_int(w_blk, bits, imp_blk)
                all_p0[:, g_idx], all_p1[:, g_idx] = (
                    sc.squeeze(-1).half().cpu(),
                    zr.squeeze(-1).half().cpu(),
                )
                codes_blk = torch.empty((rows, gs), dtype=torch.uint8, device=device)
                for j in range(gs):
                    col_g, wj = i1 + j, w_blk[:, j]
                    if bool(out_mask[col_g].item()):
                        cj = torch.zeros((rows,), dtype=torch.float32, device=device)
                        qj, ej = zr[:, 0], torch.zeros_like(wj)
                    else:
                        cj = ((wj - zr[:, 0]) / sc[:, 0]).round().clamp(0, qmax)
                        qj = cj * sc[:, 0] + zr[:, 0]
                        ej = (wj - qj) / hinv_blk[j, j].clamp_min(1e-8)
                    codes_blk[:, j], rec_quant[:, col_g], err_blk[:, j] = cj.to(torch.uint8), qj, ej
                    if use_gptq and j + 1 < gs:
                        w_blk[:, j + 1 :] -= ej[:, None] * hinv_blk[j, j + 1 :][None, :]
                all_codes[:, i1:i2] = codes_blk.cpu()
            else:
                raise ValueError(f"unsupported GPTQ format: {fmt}")
            if use_gptq and i2 < cols:
                w_work[:, i2:] -= err_blk @ hinv[i1:i2, i2:]
        if fmt == "binary_affine":
            spec: Record = {"format": "binary_affine", "shape": [rows, cols], "group_size": gs}
            tensors: dict[str, Tensor] = {
                "packed": pack_bits_1(all_s),
                "scale": all_p0,
                "mid": all_p1,
            }
        elif fmt == "two_plane":
            spec = {"format": "two_plane", "shape": [rows, cols], "group_size": gs}
            tensors = {
                "packed1": pack_bits_1(all_s),
                "packed2": pack_bits_1(all_s2),
                "scale1": all_p0,
                "scale2": all_p1,
                "mid": all_p2,
            }
        else:
            spec = {"format": "int_group", "shape": [rows, cols], "bits": bits, "group_size": gs}
            tensors = {"packed": pack_int_codes(all_codes, bits), "scale": all_p0, "zero": all_p1}
        rec_final = rec_quant
        if out_set:
            s_idx = torch.tensor(out_set, dtype=torch.long, device=device)
            q_cols: list[int] = [c for c in range(cols) if not bool(out_mask[c].item())]
            q_idx = torch.tensor(q_cols, dtype=torch.long, device=device)
            w_s_target = w_orig[:, s_idx].clone()
            if schur_eta > 0.0 and q_idx.numel() > 0:
                dw_q = (w_orig[:, q_idx] - rec_quant[:, q_idx]).to(torch.float64)
                h_qs, h_ss = h_full[q_idx][:, s_idx], h_full[s_idx][:, s_idx]
                d_ss = max(1e-5, 0.05 * float(torch.diag(h_ss).mean().item()))
                h_ss_d = h_ss + d_ss * torch.eye(len(out_set), dtype=torch.float64, device=device)
                corr = _solve(h_ss_d, (dw_q @ h_qs).T).T.to(torch.float32)
                max_corr = 0.5 * w_s_target.abs().clamp_min(1e-3)
                w_s_target = w_s_target + (schur_eta * corr).clamp(-max_corr, max_corr)
            sp_delta = (w_s_target - rec_quant[:, s_idx]).half()
            spec["addons"] = {"sparse_outliers": True}
            tensors.update(encode_sparse_residuals(sp_delta, out_set))
            rec_final = rec_quant.clone()
            rec_final[:, s_idx] += sp_delta.to(device, dtype=torch.float32)
        return spec, tensors, rec_final


def compute_vo_smooth_scales(
    v_weight: Tensor,
    o_weight: Tensor,
    o_act_absmax: Tensor,
    kv_heads: int = 8,
    groups: int = 4,
    head_dim: int = 128,
    alpha: float = 0.5,
) -> Tensor:
    o_a = o_act_absmax.detach().float().view(kv_heads, groups, head_dim).amax(dim=1).clamp_min(1e-5)
    o_w = (
        o_weight.detach()
        .float()
        .abs()
        .amax(dim=0)
        .view(kv_heads, groups, head_dim)
        .amax(dim=1)
        .clamp_min(1e-5)
    )
    v_w = v_weight.detach().float().abs().amax(dim=1).view(kv_heads, head_dim).clamp_min(1e-5)
    return (o_a.pow(alpha) / (o_w.pow(1.0 - alpha) / v_w.pow(0.5))).clamp(0.25, 4.0)


def apply_vo_smooth(
    v_weight: Tensor,
    o_weight: Tensor,
    h_o: Tensor,
    s_vo: Tensor,
    kv_heads: int = 8,
    groups: int = 4,
    head_dim: int = 128,
    seed: int = 2026,
) -> tuple[Tensor, Tensor, Tensor]:
    s_v = s_vo.reshape(kv_heads * head_dim).to(v_weight.device, dtype=torch.float32)
    s_o = (
        s_vo[:, None, :]
        .expand(kv_heads, groups, head_dim)
        .reshape(kv_heads * groups * head_dim)
        .to(o_weight.device, dtype=torch.float32)
    )
    v_new, o_new = v_weight / s_v[:, None], o_weight * s_o[None, :]
    inv_so = (1.0 / s_o).to(h_o.device, dtype=h_o.dtype)
    h_o_new = h_o * inv_so[:, None] * inv_so[None, :]
    gen = torch.Generator(device=v_weight.device).manual_seed(seed)
    tx = torch.randn((2, kv_heads, head_dim), device=v_weight.device, generator=gen)
    y_ref = tx.unsqueeze(2).expand(-1, -1, groups, -1).reshape(2, -1) @ o_weight.T
    y_new = (tx / s_vo.to(v_weight.device)[None, :, :]).unsqueeze(2).expand(
        -1, -1, groups, -1
    ).reshape(2, -1) @ o_new.T
    if float((y_ref - y_new).abs().max().item()) >= 1e-3:
        raise ValueError("V->O smooth FP invariance check failed")
    return v_new, o_new, h_o_new


def compute_shared_qkv_smooth(
    bundle: ReleaseBundle,
    act_stats: Mapping[str, Tensor],
    alpha: float,
    protected_cols: set[int],
    device: torch.device,
) -> Tensor:
    a_max = act_stats["enc_norm_out__absmax"].to(device, dtype=torch.float32)
    w_max = torch.zeros_like(a_max)
    for li, al in enumerate(bundle.attn_layers):
        a_max = torch.maximum(
            a_max, act_stats[f"blk.{li}.attn_qkv_in__absmax"].to(device, dtype=torch.float32)
        )
        for w in (al.q_weight, al.k_weight, al.v_weight):
            w_max = torch.maximum(w_max, w.to(device).abs().amax(dim=0))
    d = a_max.clamp_min(1e-5).pow(alpha) / w_max.clamp_min(1e-5).pow(1.0 - alpha)
    d = (d / d.log().median().exp()).clamp(0.125, 8.0)
    for col in protected_cols:
        if 0 <= col < d.numel():
            d[col] = 1.0
    return d


def _build_v0_head_mixed(
    w_v0: Tensor,
    h_v0: Tensor,
    base_fmt: str,
    base_bits: int,
    head5_bits: int,
    outlier_cols: Sequence[int],
    kv_heads: int,
    head_dim: int,
    damp_frac: float,
) -> tuple[Record, dict[str, Tensor], Tensor]:
    rows, cols = w_v0.shape
    if rows != kv_heads * head_dim:
        raise ValueError("head_mixed shape does not match kv_heads * head_dim")
    parts: list[object] = []
    tensors: dict[str, Tensor] = {}
    rec = torch.empty_like(w_v0)
    for h in range(kv_heads):
        r0, r1 = h * head_dim, (h + 1) * head_dim
        sp, tn, rh = gptq_quantize_matrix(
            w_v0[r0:r1],
            h_v0,
            fmt="int_group" if h == 5 else base_fmt,
            group_size=min(128, cols),
            bits=head5_bits if h == 5 else base_bits,
            damp_frac=damp_frac,
            outlier_cols=outlier_cols,
        )
        parts.append(sp)
        for k, v in tn.items():
            tensors[f"h{h}_{k}"] = v
        rec[r0:r1] = rh
    return {"format": "head_mixed", "shape": [rows, cols], "parts": parts}, tensors, rec


def build_fc_package(
    out_dir: Path,
    bundle: ReleaseBundle,
    hessians: Mapping[str, Tensor],
    device: torch.device,
    raw_captures: Sequence[Path] = (),
    tap_policy: Sequence[tuple[str, int, int]] = DEFAULT_FC_TAPS,
    cross_tap_sweep: bool = True,
    repair_enc_norm: bool = True,
    damp_frac: float = 0.03,
    name: str = "fusion",
) -> Path:
    with torch.inference_mode():
        hidden, taps = bundle.geometry.hidden, bundle.geometry.taps
        prot_by_tap = [[0] for _ in range(max(0, taps - 2))] + [[0, 1], []]
        w_fc = bundle.fc_weight.to(device)
        tap_specs: list[object] = []
        tap_tensors: list[dict[str, Tensor]] = []
        tap_recs: list[Tensor] = []
        for t in range(taps):
            wt = w_fc[:, t * hidden : (t + 1) * hidden]
            fmt, bits, gs = tap_policy[t]
            if fmt == "unchanged":
                tap_specs.append({"format": "unchanged", "shape": [hidden, hidden]})
                tap_tensors.append({})
                tap_recs.append(wt.clone())
            else:
                sp, tn, rec = gptq_quantize_matrix(
                    wt,
                    hessians[f"fc_tap.{t}"].to(device),
                    fmt=fmt,
                    group_size=min(gs, hidden),
                    bits=bits,
                    damp_frac=damp_frac,
                    outlier_cols=prot_by_tap[t],
                )
                tap_specs.append(sp)
                tap_tensors.append(tn)
                tap_recs.append(rec)
        norms: Record = {}
        pt: dict[str, Tensor] = {}
        raw_list = expand_capture_paths(raw_captures)[:12]
        if (cross_tap_sweep or repair_enc_norm) and raw_list:
            feats_list: list[Tensor] = []
            for cap_path in raw_list:
                cap = load_wsp_capture(cap_path, hidden=hidden)
                step = max(1, cap.features.shape[0] // 256)
                feats_list.append(cap.features[::step][:256].to(torch.float32))
            x_all = torch.cat(feats_list, dim=0).to(device)
            n_rows = x_all.shape[0]
            y_ref = F.linear(x_all, w_fc)
            y_hat = torch.zeros_like(y_ref)
            for t in range(taps):
                y_hat = y_hat + F.linear(x_all[:, t * hidden : (t + 1) * hidden], tap_recs[t])
            if cross_tap_sweep:
                eye = torch.eye(hidden, dtype=torch.float64, device=device)
                for t in range(taps - 1, -1, -1):
                    fmt, bits, gs = tap_policy[t]
                    if fmt == "unchanged":
                        continue
                    xt = x_all[:, t * hidden : (t + 1) * hidden]
                    wt = w_fc[:, t * hidden : (t + 1) * hidden]
                    ht = hessians[f"fc_tap.{t}"].to(device, dtype=torch.float64)
                    r_other = y_ref - y_hat - F.linear(xt, wt - tap_recs[t])
                    lam = 0.05 * float(torch.diag(ht).mean().item())
                    rhs = xt.to(torch.float64).T @ r_other.to(torch.float64) / max(1, n_rows)
                    dw_t = _solve(ht + lam * eye, rhs).to(torch.float32)
                    sp_new, tn_new, rec_new = gptq_quantize_matrix(
                        wt + 0.5 * dw_t.T,
                        hessians[f"fc_tap.{t}"].to(device),
                        fmt=fmt,
                        group_size=min(gs, hidden),
                        bits=bits,
                        damp_frac=damp_frac,
                        outlier_cols=prot_by_tap[t],
                    )
                    y_cand = y_hat - F.linear(xt, tap_recs[t]) + F.linear(xt, rec_new)
                    if float((y_ref - y_cand).square().mean().item()) < float(
                        (y_ref - y_hat).square().mean().item()
                    ):
                        y_hat, tap_specs[t], tap_tensors[t], tap_recs[t] = (
                            y_cand,
                            sp_new,
                            tn_new,
                            rec_new,
                        )
            if repair_enc_norm:
                eps = bundle.geometry.epsilon
                z_ref = y_ref * torch.rsqrt(y_ref.square().mean(-1, keepdim=True) + eps)
                z_hat = y_hat * torch.rsqrt(y_hat.square().mean(-1, keepdim=True) + eps)
                num, den = (z_hat * z_ref).sum(dim=0), (z_hat * z_hat).sum(dim=0)
                rho = 0.05 * den
                gain = ((num + rho) / (den + rho).clamp_min(1e-8)).clamp(0.85, 1.15)
                norms["enc.output_norm.weight"] = "norm__enc"
                pt["norm__enc"] = (bundle.enc_norm.to(device) * gain).cpu()
        fc_spec: Record = {
            "format": "col_mixed",
            "shape": [hidden, hidden * taps],
            "parts": tap_specs,
        }
        for t in range(taps):
            for k, v in tap_tensors[t].items():
                pt[f"fc.weight__c{t}_{k}"] = v
        manifest: Record = {
            "name": name,
            "head_mode": "tied",
            "kernel_class": "sim_wsp_fc",
            "matrices": {"fc.weight": fc_spec},
        }
        if norms:
            manifest["norms"] = norms
        return save_package(out_dir, manifest, pt)


def build_joint_package(
    out_dir: Path,
    bundle: ReleaseBundle,
    act_stats: Mapping[str, Tensor],
    calibration_captures: Sequence[Path],
    device: torch.device,
    policy: Mapping[str, tuple[str, int]] | None = None,
    fc_package: Path | None = None,
    vocab_trim_indices: Tensor | None = None,
    smooth_alpha: float = 0.35,
    use_vo_smooth: bool = True,
    use_seq_orepair: bool = True,
    ridge_scale: float = 0.5,
    v0_head5_int4: bool = True,
    damp_frac: float = 0.03,
    slots: int = 4,
    name: str = "joint",
) -> Path:
    with torch.inference_mode():
        cfg = bundle.geometry
        active_policy = dict(policy) if policy is not None else default_attn_policy(cfg.layers)
        drafter = ReleaseDrafter(bundle, device, simulate_q8_1=True)
        ref_drafter = ReleaseDrafter(bundle, device, simulate_q8_1=True)
        pm: Record = {}
        pt: dict[str, Tensor] = {}
        norms: Record = {}
        base_enc_norm = bundle.enc_norm.to(device)
        if fc_package is not None:
            fc_manifest, fc_tensors = load_package(fc_package)
            fc_spec = record(record(fc_manifest["matrices"])["fc.weight"])
            pm["fc.weight"] = fc_spec
            for k, v in fc_tensors.items():
                if k.startswith("fc.weight__"):
                    pt[k] = v
            drafter.fc_weight, _ = decode_matrix(
                fc_spec,
                fc_tensors,
                "fc.weight__",
                bundle.fc_weight.cpu(),
                bundle.gguf_tensor_bytes["fc.weight"],
                device,
            )
            raw_fc_norms = fc_manifest.get("norms")
            if raw_fc_norms is not None:
                fc_norms = record(raw_fc_norms)
                if "enc.output_norm.weight" in fc_norms:
                    base_enc_norm = fc_tensors[string(fc_norms["enc.output_norm.weight"])].to(
                        device
                    )
        if vocab_trim_indices is not None:
            drafter.active_shortlist_indices = vocab_trim_indices.long().to(device)
            pt["shortlist_trim_indices"] = vocab_trim_indices.cpu().to(torch.int32)
        sq_d: Tensor | None = None
        if smooth_alpha > 0.0:
            sq_d = compute_shared_qkv_smooth(bundle, act_stats, smooth_alpha, {0, 177, 850}, device)
            norms["enc.output_norm.weight"] = "norm__enc"
            pt["norm__enc"] = (base_enc_norm / sq_d).cpu()
            drafter.enc_norm = base_enc_norm / sq_d
            for li in range(cfg.layers):
                norms[f"blk.{li}.attn_norm.weight"] = f"norm__attn_{li}"
                scaled = bundle.attn_layers[li].attn_norm.to(device) / sq_d
                pt[f"norm__attn_{li}"] = scaled.cpu()
                drafter.attn_layers[li].attn_norm = scaled
        elif fc_package is not None:
            drafter.enc_norm = base_enc_norm
            norms["enc.output_norm.weight"] = "norm__enc"
            pt["norm__enc"] = base_enc_norm.cpu()
        seq_enc_c: list[Tensor] = []
        seq_enc_r: list[Tensor] = []
        seq_anchors: list[list[int]] = []
        cand_states: list[Tensor] = []
        ref_states: list[Tensor] = []
        for cap_path in expand_capture_paths(calibration_captures):
            cap = load_wsp_capture(cap_path, hidden=cfg.hidden)
            if not cap.anchors:
                continue
            step = max(1, len(cap.anchors) // 16)
            sub_a = list(cap.anchors[::step][:16])
            needed = set(cap.tokens[: max(sub_a) + 1])
            drafter.prefetch_missing_rows(needed)
            ref_drafter.prefetch_missing_rows(needed)
            max_ctx = max(sub_a)
            seq_enc_c.append(drafter.encode(cap.features, max_ctx, fused=cap.fused).cpu())
            seq_enc_r.append(ref_drafter.encode(cap.features, max_ctx, fused=cap.fused).cpu())
            seq_anchors.append(sub_a)
            count = len(sub_a)
            st_c = drafter.mask_row.cpu()[None, None, :].expand(count, slots, cfg.hidden).clone()
            st_c[:, 0, :] = drafter.embed_tokens([cap.tokens[a] for a in sub_a]).cpu()
            cand_states.append(st_c.reshape(count * slots, cfg.hidden))
            st_r = (
                ref_drafter.mask_row.cpu()[None, None, :].expand(count, slots, cfg.hidden).clone()
            )
            st_r[:, 0, :] = ref_drafter.embed_tokens([cap.tokens[a] for a in sub_a]).cpu()
            ref_states.append(st_r.reshape(count * slots, cfg.hidden))
        h_enc = torch.zeros((cfg.hidden, cfg.hidden), dtype=torch.float64, device=device)
        n_enc = 0
        for ec in seq_enc_c:
            eg = ec.to(device)
            h_enc.add_((eg.T @ eg).to(torch.float64))
            n_enc += int(eg.shape[0])
        h_enc_f = (h_enc / max(1, n_enc)).to(torch.float32)
        groups, heads = cfg.heads // cfg.kv_heads, cfg.kv_heads
        o_dim = cfg.heads * cfg.head_dim
        gs_attn, gs_o = min(128, cfg.hidden), min(128, o_dim)
        eye_o = torch.eye(o_dim, dtype=torch.float64, device=device)
        for li in range(cfg.layers):
            final = li == cfg.layers - 1
            al, al_ref, fl = (
                drafter.attn_layers[li],
                ref_drafter.attn_layers[li],
                drafter.ffn_layers[li],
            )
            wq_base = (
                al_ref.q_weight * sq_d[None, :] if sq_d is not None else al_ref.q_weight.clone()
            )
            wk_base = (
                al_ref.k_weight * sq_d[None, :] if sq_d is not None else al_ref.k_weight.clone()
            )
            wv_base = (
                al_ref.v_weight * sq_d[None, :] if sq_d is not None else al_ref.v_weight.clone()
            )
            wo_base = al_ref.o_weight.clone()
            if use_vo_smooth:
                s_vo = compute_vo_smooth_scales(
                    wv_base,
                    wo_base,
                    act_stats[f"blk.{li}.attn_o_in__absmax"].to(device),
                    kv_heads=heads,
                    groups=groups,
                    head_dim=cfg.head_dim,
                    alpha=0.5,
                )
                s_vo = (s_vo / s_vo.log().median(dim=-1, keepdim=True).values.exp()).clamp(0.5, 2.0)
                s_v = s_vo.reshape(heads * cfg.head_dim).to(device)
                s_o = s_vo[:, None, :].expand(heads, groups, cfg.head_dim).reshape(o_dim).to(device)
                wv_base, wo_base = wv_base / s_v[:, None], wo_base * s_o[None, :]
            h_qkv = torch.zeros((cfg.hidden, cfg.hidden), dtype=torch.float64, device=device)
            n_qkv = 0
            for st in cand_states:
                n_g = rms(st.to(device), al.attn_norm, cfg.epsilon)
                h_qkv.add_((n_g.T @ n_g).to(torch.float64))
                n_qkv += int(n_g.shape[0])
            h_q = (h_qkv / max(1, n_qkv)).to(torch.float32)
            h_kv = 0.7 * h_enc_f + 0.3 * h_q
            for suffix, w_src, h_mat, prot in (
                ("attn_q", wq_base, h_q, (0, 850)),
                ("attn_k", wk_base, h_kv, (0, 177, 850)),
                ("attn_v", wv_base, h_kv, (0, 177, 850)),
            ):
                mname = f"blk.{li}.{suffix}.weight"
                fmt, bits = active_policy[mname]
                if fmt != "unchanged":
                    if v0_head5_int4 and mname == "blk.0.attn_v.weight" and heads > 5:
                        sp, tn, rec = _build_v0_head_mixed(
                            w_src, h_mat, fmt, bits, 4, prot, heads, cfg.head_dim, damp_frac
                        )
                    else:
                        sp, tn, rec = gptq_quantize_matrix(
                            w_src,
                            h_mat,
                            fmt=fmt,
                            group_size=gs_attn,
                            bits=bits,
                            damp_frac=damp_frac,
                            outlier_cols=prot,
                        )
                    pm[mname] = sp
                    for k, v in tn.items():
                        pt[f"{mname}__{k}"] = v
                else:
                    rec = w_src
                if suffix == "attn_q":
                    al.q_weight = rec
                elif suffix == "attn_k":
                    al.k_weight = rec
                else:
                    al.v_weight = rec
            h_o = torch.zeros((o_dim, o_dim), dtype=torch.float64, device=device)
            xt_dy = torch.zeros((o_dim, cfg.hidden), dtype=torch.float64, device=device)
            n_o = 0
            cand_atts: list[Tensor] = []
            ref_o_outs: list[Tensor] = []
            for s_idx, anchors in enumerate(seq_anchors):
                last = max(anchors)
                ctx_kc, ctx_vc = drafter.layer_context(seq_enc_c[s_idx].to(device)[:last], al)
                _, att_c = drafter.attention_step(
                    ctx_kc, ctx_vc, cand_states[s_idx].to(device), anchors, al, final, slots
                )
                cand_atts.append(att_c.cpu())
                ctx_kr, ctx_vr = ref_drafter.layer_context(
                    seq_enc_r[s_idx].to(device)[:last], al_ref
                )
                _, att_r = ref_drafter.attention_step(
                    ctx_kr, ctx_vr, ref_states[s_idx].to(device), anchors, al_ref, final, slots
                )
                y_r = ref_drafter.linear(att_r, al_ref.o_weight)
                ref_o_outs.append(y_r.cpu())
                xc = att_c.to(torch.float64)
                h_o.add_(xc.T @ xc)
                xt_dy.add_(xc.T @ (y_r - F.linear(att_c, wo_base)).to(torch.float64))
                n_o += int(xc.shape[0])
            h_o_f = (h_o / max(1, n_o)).to(torch.float32)
            oname = f"blk.{li}.attn_output.weight"
            ofmt, obits = active_policy[oname]
            w_o_target = wo_base
            if use_seq_orepair and ridge_scale > 0.0 and ofmt != "binary_affine":
                lam = 0.05 * float(torch.diag(h_o).mean().item())
                w_o_target = (
                    wo_base + ridge_scale * _solve(h_o + lam * eye_o, xt_dy).to(torch.float32).T
                )
            if ofmt != "unchanged":
                sp_o, tn_o, rec_o = gptq_quantize_matrix(
                    w_o_target, h_o_f, fmt=ofmt, group_size=gs_o, bits=obits, damp_frac=damp_frac
                )
                if use_seq_orepair:
                    num_g = torch.zeros((cfg.hidden,), dtype=torch.float64, device=device)
                    den_g = torch.zeros((cfg.hidden,), dtype=torch.float64, device=device)
                    for att_c, y_r in zip(cand_atts, ref_o_outs, strict=True):
                        yh = F.linear(att_c.to(device), rec_o).to(torch.float64)
                        yr = y_r.to(device, dtype=torch.float64)
                        num_g.add_((yh * yr).sum(dim=0))
                        den_g.add_((yh * yh).sum(dim=0))
                    gains = (
                        (num_g / den_g.clamp_min(1e-8)).clamp(0.92, 1.08).to(torch.float32).cpu()
                    )
                    for tk in ("scale", "mid", "scale1", "scale2", "zero"):
                        if tk in tn_o:
                            tn_o[tk] = (tn_o[tk].float() * gains[:, None]).half()
                    rec_o, _ = decode_matrix(
                        sp_o,
                        tn_o,
                        "",
                        al_ref.o_weight.cpu(),
                        bundle.gguf_tensor_bytes[oname],
                        device,
                    )
                pm[oname] = sp_o
                for k, v in tn_o.items():
                    pt[f"{oname}__{k}"] = v
                al.o_weight = rec_o
            else:
                al.o_weight = wo_base
            new_c: list[Tensor] = []
            new_r: list[Tensor] = []
            for s_idx in range(len(seq_anchors)):
                resc = cand_states[s_idx].to(device) + drafter.linear(
                    cand_atts[s_idx].to(device), al.o_weight
                )
                new_c.append((resc + drafter.ffn(rms(resc, al.ffn_norm, cfg.epsilon), fl)).cpu())
                resr = ref_states[s_idx].to(device) + ref_o_outs[s_idx].to(device)
                new_r.append(
                    (resr + ref_drafter.ffn(rms(resr, al_ref.ffn_norm, cfg.epsilon), fl)).cpu()
                )
            cand_states, ref_states = new_c, new_r
        manifest: Record = {
            "name": name,
            "head_mode": "tied",
            "kernel_class": "sim_wsp_r2_joint" if fc_package is not None else "sim_wsp_r2_attn",
            "matrices": pm,
        }
        if vocab_trim_indices is not None:
            manifest["shortlist_trim"] = {"keep_rows": int(vocab_trim_indices.numel())}
        if norms:
            manifest["norms"] = norms
        del drafter, ref_drafter
        gc.collect()
        return save_package(out_dir, manifest, pt)


def apply_package_to_drafter(
    package_dir: Path,
    bundle: ReleaseBundle,
    device: torch.device,
    simulate_q8_1: bool = False,
) -> tuple[ReleaseDrafter, Record]:
    manifest, tensors = load_package(package_dir)
    drafter = ReleaseDrafter(bundle, device, simulate_q8_1=simulate_q8_1)
    mods = record(manifest.get("matrices", {}))
    norm_mods = record(manifest.get("norms", {}))
    ref_map: dict[str, tuple[Tensor, int]] = {
        "fc.weight": (bundle.fc_weight, bundle.gguf_tensor_bytes["fc.weight"]),
    }
    if "token_embd.shortlist" in bundle.gguf_tensor_bytes:
        ref_map["token_embd.shortlist"] = (
            bundle.shortlist_rows,
            bundle.gguf_tensor_bytes["token_embd.shortlist"],
        )
    for i, al in enumerate(bundle.attn_layers):
        for suffix, w in (
            ("attn_q", al.q_weight),
            ("attn_k", al.k_weight),
            ("attn_v", al.v_weight),
            ("attn_output", al.o_weight),
        ):
            mname = f"blk.{i}.{suffix}.weight"
            ref_map[mname] = (w, bundle.gguf_tensor_bytes[mname])
    total_delta = 0
    modified_bytes = 0
    modified_elems = 0
    per_tensor: Record = {}
    if "shortlist_trim" in manifest:
        keep_n = integer(record(manifest["shortlist_trim"])["keep_rows"])
        idx_t = tensors["shortlist_trim_indices"]
        if (
            idx_t.dtype != torch.int32
            or tuple(idx_t.shape) != (keep_n,)
            or int(_unique(idx_t).numel()) != keep_n
            or int(idx_t.min().item()) < 0
            or int(idx_t.max().item()) >= len(bundle.shortlist_ids)
        ):
            raise ValueError("invalid shortlist_trim_indices")
        drafter.active_shortlist_indices = idx_t.long().to(device)
        if (
            "token_embd.shortlist" not in mods
            and "token_embd.shortlist" in bundle.gguf_tensor_bytes
        ):
            full_nb = bundle.gguf_tensor_bytes["token_embd.shortlist"]
            kept_nb = int(round(full_nb * (keep_n / len(bundle.shortlist_ids))))
            total_delta += kept_nb - full_nb
            modified_bytes += kept_nb
            modified_elems += keep_n * bundle.geometry.hidden
            per_tensor["token_embd.shortlist"] = {
                "format": "q4k_shortlist_trim",
                "keep_rows": keep_n,
                "bytes": kept_nb,
            }
    for name, raw_spec in mods.items():
        if name not in ref_map:
            raise ValueError(f"unknown or forbidden matrix in WSP package: {name}")
        spec = record(raw_spec)
        ref_w, ref_nb = ref_map[name]
        rec, nb = decode_matrix(spec, tensors, f"{name}__", ref_w, ref_nb, device)
        if name == "fc.weight":
            drafter.fc_weight = rec
        elif name == "token_embd.shortlist":
            drafter.shortlist_rows = rec
            drafter.scoring_rows = rec
        else:
            parts = name.split(".")
            layer = drafter.attn_layers[int(parts[1])]
            if parts[2] == "attn_q":
                layer.q_weight = rec
            elif parts[2] == "attn_k":
                layer.k_weight = rec
            elif parts[2] == "attn_v":
                layer.v_weight = rec
            else:
                layer.o_weight = rec
        total_delta += nb - ref_nb
        modified_bytes += nb
        modified_elems += int(ref_w.numel())
        per_tensor[name] = {
            "format": string(spec["format"]),
            "bytes": nb,
            "ref_bytes": ref_nb,
            "bpw": round(8.0 * nb / ref_w.numel(), 3),
        }
    for norm_name, raw_key in norm_mods.items():
        nv = tensors[string(raw_key)]
        if nv.dtype != torch.float32 or not bool(torch.isfinite(nv).all()):
            raise ValueError(f"invalid norm tensor: {norm_name}")
        if norm_name == "enc.output_norm.weight":
            drafter.enc_norm = nv.to(device)
        elif norm_name == "output_norm.weight":
            drafter.out_norm = nv.to(device)
        else:
            parts = norm_name.split(".")
            layer = drafter.attn_layers[int(parts[1])]
            if parts[2] == "attn_norm":
                layer.attn_norm = nv.to(device)
            elif parts[2] == "attn_q_norm":
                layer.q_norm = nv.to(device)
            elif parts[2] == "attn_k_norm":
                layer.k_norm = nv.to(device)
            else:
                layer.ffn_norm = nv.to(device)
    for i, fl in enumerate(drafter.ffn_layers):
        if (
            tensor_sha256(fl.gate_signs) != bundle.reference_digests[f"blk.{i}.ffn_gate.signs"]
            or tensor_sha256(fl.up_signs) != bundle.reference_digests[f"blk.{i}.ffn_up.signs"]
            or tensor_sha256(fl.down_signs) != bundle.reference_digests[f"blk.{i}.ffn_down.signs"]
        ):
            raise ValueError(f"FFN 1-bit signs modified at layer {i}")
    total_storage = bundle.file_bytes + total_delta
    accounting: Record = {
        "candidate_name": string(manifest.get("name", package_dir.name)),
        "storage_bytes": int(total_storage),
        "storage_mb": round(total_storage / 1e6, 2),
        "delta_mb": round(total_delta / 1e6, 2),
        "modified_bytes": int(modified_bytes),
        "modified_bpw": round(8.0 * modified_bytes / modified_elems, 3) if modified_elems else 0.0,
        "per_tensor": per_tensor,
    }
    return drafter, accounting
