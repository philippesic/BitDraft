from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bitdraft.config import FEED_FORWARD_GROUP, PARAMETER_GROUPS, PLAIN_GROUPS, Features
from bitdraft.io import Record, boolean, integer, number, sequence
from bitdraft.model.binary_update import BinaryUpdate
from bitdraft.model.gguf_io import decode_raw_kv
from bitdraft.model.w1m import (
    FEATURE_ATTRIBUTES,
    PARAMETER_SUFFIXES,
    FeedForwardTable,
    Projection,
    Table,
    _apply_rope,
    _rope_tables,
    cache_storage,
    feature_parameters,
    rms,
)

GLIMMER_TARGET_LAYERS: tuple[int, ...] = (2, 14, 26, 38, 50)
GLIMMER_MASK_TOKEN_ID: int = 201818
GLIMMER_VOCAB_SIZE: int = 202048
GLIMMER_OUTPUT_MULTIPLIER: float = 0.19611613513818404
GLIMMER_LOGIT_SOFTCAP: float = 20.0


@dataclass(frozen=True)
class DFlash2Geometry:
    hidden: int = 6656
    intermediate: int = 19968
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    layers: int = 5
    slots: int = 16
    target_layers: tuple[int, ...] = GLIMMER_TARGET_LAYERS
    window: int = 2048
    swa_pattern: tuple[bool, ...] = (True, True, True, True, True)
    epsilon: float = 1e-5
    theta: float = 500000.0
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    logit_scale: float = 0.0
    final_logit_softcapping: float = 0.0
    selector_softcap_after_correction: bool = False
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        sizes = (
            self.hidden,
            self.intermediate,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.layers,
            self.slots,
            self.window,
        )
        if any(type(v) is not int or v < 1 for v in sizes):
            raise ValueError("invalid DFlash2 geometry dimensions")
        if self.heads % self.kv_heads or self.head_dim % 2:
            raise ValueError("invalid grouped rotary geometry")
        if not self.target_layers or any(type(v) is not int or v < 0 for v in self.target_layers):
            raise ValueError("invalid target_layers")
        if len(self.swa_pattern) != self.layers or any(
            type(v) is not bool for v in self.swa_pattern
        ):
            raise ValueError("swa_pattern must have one bool per layer")
        if (
            not math.isfinite(self.epsilon)
            or self.epsilon <= 0
            or not math.isfinite(self.theta)
            or self.theta <= 0
            or not math.isfinite(self.logit_scale)
            or self.logit_scale < 0
            or not math.isfinite(self.final_logit_softcapping)
            or self.final_logit_softcapping < 0
        ):
            raise ValueError("invalid numerical constants")
        if self.conv_kernel_size < 0 or self.conv_group_size < 0:
            raise ValueError("invalid conv parameters")
        if self.conv_kernel_size > 0:
            if self.conv_group_size < 1 or self.hidden % self.conv_group_size != 0:
                raise ValueError("hidden must be divisible by conv_group_size")
        if self.selector_rank < 0 or self.selector_top_k < 0:
            raise ValueError("invalid selector parameters")
        if self.selector_rank > 0:
            if self.selector_top_k < 1:
                raise ValueError("selector_top_k must be >= 1 when selector_rank > 0")
            if self.hidden < self.selector_top_k * (self.selector_top_k + 1):
                raise ValueError("hidden size too small for DFlash2 selector lattice")

    @property
    def taps(self) -> int:
        return len(self.target_layers)

    @property
    def has_conv(self) -> bool:
        return self.conv_kernel_size > 0 and self.conv_group_size > 0

    @property
    def has_selector(self) -> bool:
        return self.selector_rank > 0 and self.selector_top_k > 0

    @property
    def conv_groups(self) -> int:
        return self.hidden // self.conv_group_size if self.has_conv else 0

    @property
    def conv_projected(self) -> int:
        return 2 * self.conv_kernel_size * self.conv_groups if self.has_conv else 0

    @classmethod
    def glimmer_official(cls) -> DFlash2Geometry:
        return cls()

    @classmethod
    def tiny_synthetic(
        cls,
        *,
        layers: int = 2,
        hidden: int = 256,
        intermediate: int = 256,
        heads: int = 4,
        kv_heads: int = 2,
        head_dim: int = 64,
        slots: int = 8,
        window: int = 32,
        conv_kernel_size: int = 2,
        conv_group_size: int = 64,
        selector_rank: int = 32,
        selector_top_k: int = 8,
        selector_softcap_after_correction: bool = False,
        tie_word_embeddings: bool = False,
    ) -> DFlash2Geometry:
        return cls(
            hidden=hidden,
            intermediate=intermediate,
            heads=heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            layers=layers,
            slots=slots,
            target_layers=GLIMMER_TARGET_LAYERS,
            window=window,
            swa_pattern=tuple(True for _ in range(layers)),
            epsilon=1e-5,
            theta=500000.0,
            conv_kernel_size=conv_kernel_size,
            conv_group_size=conv_group_size,
            selector_rank=selector_rank,
            selector_top_k=selector_top_k,
            logit_scale=GLIMMER_OUTPUT_MULTIPLIER,
            final_logit_softcapping=GLIMMER_LOGIT_SOFTCAP,
            selector_softcap_after_correction=selector_softcap_after_correction,
            tie_word_embeddings=tie_word_embeddings,
        )

    def to_dict(self) -> Record:
        return {
            "hidden": self.hidden,
            "intermediate": self.intermediate,
            "heads": self.heads,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "layers": self.layers,
            "slots": self.slots,
            "target_layers": list(self.target_layers),
            "window": self.window,
            "swa_pattern": list(self.swa_pattern),
            "epsilon": self.epsilon,
            "theta": self.theta,
            "conv_kernel_size": self.conv_kernel_size,
            "conv_group_size": self.conv_group_size,
            "selector_rank": self.selector_rank,
            "selector_top_k": self.selector_top_k,
            "logit_scale": self.logit_scale,
            "final_logit_softcapping": self.final_logit_softcapping,
            "selector_softcap_after_correction": self.selector_softcap_after_correction,
            "tie_word_embeddings": self.tie_word_embeddings,
        }

    @classmethod
    def from_dict(cls, raw: Record | None) -> DFlash2Geometry:
        if raw is None:
            return cls()
        d = cls()
        if set(raw) - set(d.to_dict()):
            raise ValueError("unknown DFlash2Geometry fields")
        layers = integer(raw.get("layers", d.layers))
        swa_raw = raw.get("swa_pattern")
        swa = (
            tuple(boolean(v) for v in sequence(swa_raw))
            if swa_raw is not None
            else tuple(True for _ in range(layers))
        )
        taps_raw = raw.get("target_layers")
        taps = (
            tuple(integer(v) for v in sequence(taps_raw))
            if taps_raw is not None
            else d.target_layers
        )
        return cls(
            hidden=integer(raw.get("hidden", d.hidden)),
            intermediate=integer(raw.get("intermediate", d.intermediate)),
            heads=integer(raw.get("heads", d.heads)),
            kv_heads=integer(raw.get("kv_heads", d.kv_heads)),
            head_dim=integer(raw.get("head_dim", d.head_dim)),
            layers=layers,
            slots=integer(raw.get("slots", d.slots)),
            target_layers=taps,
            window=integer(raw.get("window", d.window)),
            swa_pattern=swa,
            epsilon=number(raw.get("epsilon", d.epsilon)),
            theta=number(raw.get("theta", d.theta)),
            conv_kernel_size=integer(raw.get("conv_kernel_size", d.conv_kernel_size)),
            conv_group_size=integer(raw.get("conv_group_size", d.conv_group_size)),
            selector_rank=integer(raw.get("selector_rank", d.selector_rank)),
            selector_top_k=integer(raw.get("selector_top_k", d.selector_top_k)),
            logit_scale=number(raw.get("logit_scale", d.logit_scale)),
            final_logit_softcapping=number(
                raw.get("final_logit_softcapping", d.final_logit_softcapping)
            ),
            selector_softcap_after_correction=boolean(
                raw.get("selector_softcap_after_correction", d.selector_softcap_after_correction)
            ),
            tie_word_embeddings=boolean(raw.get("tie_word_embeddings", d.tie_word_embeddings)),
        )


def dflash2_shapes(cfg: DFlash2Geometry, vocab_size: int) -> dict[str, tuple[int, ...]]:
    result: dict[str, tuple[int, ...]] = {
        "fc.weight": (cfg.hidden, cfg.hidden * cfg.taps),
        "enc.output_norm.weight": (cfg.hidden,),
        "output_norm.weight": (cfg.hidden,),
    }
    if cfg.has_selector:
        result["selector_predecessor.weight"] = (vocab_size, cfg.selector_rank)
        result["selector_successor.weight"] = (vocab_size, cfg.selector_rank)
        result["selector_hidden.weight"] = (cfg.selector_rank, cfg.hidden)
    layer_shapes: dict[str, tuple[int, ...]] = {
        "attn_norm.weight": (cfg.hidden,),
        "attn_q_norm.weight": (cfg.head_dim,),
        "attn_k_norm.weight": (cfg.head_dim,),
        "ffn_norm.weight": (cfg.hidden,),
        "attn_q.weight": (cfg.heads * cfg.head_dim, cfg.hidden),
        "attn_k.weight": (cfg.kv_heads * cfg.head_dim, cfg.hidden),
        "attn_v.weight": (cfg.kv_heads * cfg.head_dim, cfg.hidden),
        "attn_output.weight": (cfg.hidden, cfg.heads * cfg.head_dim),
        "ffn_gate.weight": (cfg.intermediate, cfg.hidden),
        "ffn_up.weight": (cfg.intermediate, cfg.hidden),
        "ffn_down.weight": (cfg.hidden, cfg.intermediate),
    }
    if cfg.has_conv:
        layer_shapes["attn_conv_base"] = (2, cfg.conv_kernel_size, cfg.hidden)
        layer_shapes["attn_conv_proj.weight"] = (cfg.conv_projected, cfg.hidden)
        layer_shapes["ffn_conv_base"] = (2, cfg.conv_kernel_size, cfg.hidden)
        layer_shapes["ffn_conv_proj.weight"] = (cfg.conv_projected, cfg.hidden)
    for index in range(cfg.layers):
        for suffix, shape in layer_shapes.items():
            result[f"blk.{index}.{suffix}"] = shape
    return result


def is_dflash2_ffn(name: str) -> bool:
    return name.endswith((".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"))


def is_dflash2_quantized_table(name: str) -> bool:
    return name == "fc.weight" or name.endswith(
        (".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight")
    )


def is_dflash2_aux_frozen(name: str) -> bool:
    return name.endswith(
        (
            ".attn_conv_base",
            ".attn_conv_proj.weight",
            ".ffn_conv_base",
            ".ffn_conv_proj.weight",
        )
    ) or name in (
        "selector_predecessor.weight",
        "selector_successor.weight",
        "selector_hidden.weight",
    )


def dflash2_conv(
    hidden: Tensor,
    dynamic: Tensor,
    base: Tensor,
    side: int,
    *,
    n_blocks: int,
    block_size: int,
    group_size: int,
) -> Tensor:
    # Exact match to upstream llama.cpp src/models/dflash2.cpp:build_dflash2_conv.
    n_tokens, hidden_size = int(hidden.shape[0]), int(hidden.shape[1])
    kernel_size = int(base.shape[1])
    n_groups = hidden_size // group_size
    if n_tokens != n_blocks * block_size or side not in (0, 1):
        raise ValueError("invalid dflash2_conv arguments")

    blocks = hidden.reshape(n_blocks, block_size, hidden_size)
    coeffs = dynamic.reshape(n_tokens, 2, kernel_size, n_groups)[:, side, :, :]
    coeff_all = (
        coeffs.unsqueeze(-1)
        .expand(n_tokens, kernel_size, n_groups, group_size)
        .reshape(n_tokens, kernel_size, hidden_size)
    )
    weight_all = coeff_all + base[side].unsqueeze(0)

    n_taps = min(kernel_size, block_size)
    result: Tensor | None = None
    for tap in range(n_taps):
        if tap == 0:
            vals = blocks
        else:
            prev = blocks[:, : block_size - tap, :]
            vals = F.pad(prev, (0, 0, tap, 0))
        term = weight_all[:, tap, :] * vals.reshape(n_tokens, hidden_size)
        result = term if result is None else result + term
    assert result is not None
    return result


def _cache(value: Tensor, update: BinaryUpdate | None) -> Tensor:
    return cache_storage(value) if update is None else cache_storage(value, update)


def _project(
    layer: Projection | FeedForwardTable, value: Tensor, update: BinaryUpdate | None
) -> Tensor:
    if update is None:
        return layer.forward(value)
    if not isinstance(layer, Projection):
        raise ValueError("guarded updates require binary projections")
    return layer.forward(value, update)


FeedForwardFactory = Callable[[str], tuple[Projection, Projection, Projection | FeedForwardTable]]


class DFlash2Layer(nn.Module):
    attn_conv_base: Tensor | None
    ffn_conv_base: Tensor | None

    def __init__(
        self,
        tensors: dict[str, Tensor],
        prefix: str,
        geometry: DFlash2Geometry,
        plain: bool = False,
        gate_up_bits: int = 8,
        ffn_factory: FeedForwardFactory | None = None,
    ) -> None:
        super().__init__()
        self.geometry = geometry
        self.attn_norm = nn.Parameter(tensors[prefix + "attn_norm.weight"].float().clone())
        self.q_norm = nn.Parameter(tensors[prefix + "attn_q_norm.weight"].float().clone())
        self.k_norm = nn.Parameter(tensors[prefix + "attn_k_norm.weight"].float().clone())
        self.ffn_norm = nn.Parameter(tensors[prefix + "ffn_norm.weight"].float().clone())

        self.query = Table(tensors[prefix + "attn_q.weight"])
        self.key = Table(tensors[prefix + "attn_k.weight"])
        self.value = Table(tensors[prefix + "attn_v.weight"])
        self.output = Table(tensors[prefix + "attn_output.weight"])

        if geometry.has_conv:
            self.register_buffer(
                "attn_conv_base", tensors[prefix + "attn_conv_base"].detach().float().clone()
            )
            self.attn_conv_proj: Table | None = Table(tensors[prefix + "attn_conv_proj.weight"])
            self.register_buffer(
                "ffn_conv_base", tensors[prefix + "ffn_conv_base"].detach().float().clone()
            )
            self.ffn_conv_proj: Table | None = Table(tensors[prefix + "ffn_conv_proj.weight"])
        else:
            self.register_buffer("attn_conv_base", None)
            self.attn_conv_proj = None
            self.register_buffer("ffn_conv_base", None)
            self.ffn_conv_proj = None

        self.gate: Projection | FeedForwardTable
        self.up: Projection | FeedForwardTable
        self.down: Projection | FeedForwardTable
        if ffn_factory is not None:
            if plain:
                raise ValueError("a binary FFN factory cannot be used with plain weights")
            self.gate, self.up, self.down = ffn_factory(prefix)
            return
        if plain:
            self.gate = FeedForwardTable(tensors[prefix + "ffn_gate.weight"])
            self.up = FeedForwardTable(tensors[prefix + "ffn_up.weight"])
            self.down = FeedForwardTable(tensors[prefix + "ffn_down.weight"])
            return

        gain = nn.Parameter(torch.zeros(geometry.hidden))
        clip = nn.Parameter(torch.tensor(0.0))
        self.gate = Projection(tensors[prefix + "ffn_gate.weight"], gate_up_bits, gain, clip)
        self.up = Projection(tensors[prefix + "ffn_up.weight"], gate_up_bits, gain, clip)
        self.down = Projection(
            tensors[prefix + "ffn_down.weight"],
            8,
            nn.Parameter(torch.zeros(geometry.intermediate)),
            nn.Parameter(torch.tensor(0.0)),
        )

    def context(
        self,
        encoded: Tensor,
        positions: Tensor,
        update: BinaryUpdate | None = None,
        rope_tables: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        cfg = self.geometry
        key = self.key.forward(encoded).view(-1, cfg.kv_heads, cfg.head_dim)
        value = self.value.forward(encoded).view(-1, cfg.kv_heads, cfg.head_dim)
        cos, sin = (
            _rope_tables(positions, cfg.head_dim, cfg.theta) if rope_tables is None else rope_tables
        )
        return _cache(_apply_rope(rms(key, self.k_norm, cfg.epsilon), cos, sin), update), (
            _cache(value, update)
        )

    def attend(
        self,
        state: Tensor,
        context: tuple[Tensor, Tensor],
        positions: Tensor,
        allowed: Tensor,
        slot_allowed: Tensor | None,
        update: BinaryUpdate | None = None,
        rope_tables: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        cfg = self.geometry
        count, slots, length = (
            int(positions.shape[0]),
            int(positions.shape[1]),
            int(context[0].shape[0]),
        )
        groups, heads = cfg.heads // cfg.kv_heads, cfg.kv_heads
        cos, sin = (
            _rope_tables(positions.reshape(-1), cfg.head_dim, cfg.theta)
            if rope_tables is None
            else rope_tables
        )
        norm = rms(state, self.attn_norm, cfg.epsilon)
        attn_dynamic: Tensor | None = None
        if self.attn_conv_proj is not None and self.attn_conv_base is not None:
            attn_dynamic = self.attn_conv_proj.forward(norm)
            norm = dflash2_conv(
                norm,
                attn_dynamic,
                self.attn_conv_base,
                side=0,
                n_blocks=count,
                block_size=slots,
                group_size=cfg.conv_group_size,
            )

        query = _apply_rope(
            rms(
                self.query.forward(norm).view(-1, cfg.heads, cfg.head_dim), self.q_norm, cfg.epsilon
            ),
            cos,
            sin,
        )
        key = _cache(
            _apply_rope(
                rms(self.key.forward(norm).view(-1, heads, cfg.head_dim), self.k_norm, cfg.epsilon),
                cos,
                sin,
            ),
            update,
        )
        value = _cache(self.value.forward(norm).view(-1, heads, cfg.head_dim), update)
        query = (
            query.view(count, slots, heads, groups, cfg.head_dim)
            .permute(2, 0, 3, 1, 4)
            .reshape(heads, count, groups * slots, cfg.head_dim)
        )
        scale = math.sqrt(cfg.head_dim)
        context_scores = torch.matmul(
            query.view(heads, count * groups * slots, cfg.head_dim), context[0].permute(1, 2, 0)
        ).view(heads, count, groups, slots, length)
        context_scores.div_(scale).masked_fill_(~allowed[None, :, None], -torch.inf)
        slot_scores = torch.matmul(
            query, key.view(count, slots, heads, cfg.head_dim).permute(2, 0, 3, 1)
        ).view(heads, count, groups, slots, slots)
        slot_scores.div_(scale)
        if slot_allowed is not None:
            slot_scores.masked_fill_(~slot_allowed, -torch.inf)
        weights = F.softmax(torch.cat((context_scores, slot_scores), -1), -1)
        context_weights, slot_weights = weights.split_with_sizes([length, slots], -1)
        attended = torch.matmul(
            context_weights.view(heads, count * groups * slots, length),
            context[1].permute(1, 0, 2),
        ).view(heads, count, groups, slots, cfg.head_dim) + torch.matmul(
            slot_weights.view(heads, count, groups * slots, slots),
            value.view(count, slots, heads, cfg.head_dim).permute(2, 0, 1, 3),
        ).view(heads, count, groups, slots, cfg.head_dim)
        attn_out = self.output.forward(attended.permute(1, 3, 0, 2, 4).reshape(count * slots, -1))
        if attn_dynamic is not None and self.attn_conv_base is not None:
            attn_out = dflash2_conv(
                attn_out,
                attn_dynamic,
                self.attn_conv_base,
                side=1,
                n_blocks=count,
                block_size=slots,
                group_size=cfg.conv_group_size,
            )
        return state + attn_out

    def prepare_ffn_input(
        self, residual: Tensor, n_blocks: int, block_size: int
    ) -> tuple[Tensor, Tensor | None]:
        norm = rms(residual, self.ffn_norm, self.geometry.epsilon)
        if self.ffn_conv_proj is None or self.ffn_conv_base is None:
            return norm, None
        ffn_dynamic = self.ffn_conv_proj.forward(norm)
        conv_in = dflash2_conv(
            norm,
            ffn_dynamic,
            self.ffn_conv_base,
            side=0,
            n_blocks=n_blocks,
            block_size=block_size,
            group_size=self.geometry.conv_group_size,
        )
        return conv_in, ffn_dynamic

    def finish_ffn_output(
        self,
        residual: Tensor,
        ffn_out: Tensor,
        ffn_dynamic: Tensor | None,
        n_blocks: int,
        block_size: int,
    ) -> Tensor:
        if ffn_dynamic is not None and self.ffn_conv_base is not None:
            ffn_out = dflash2_conv(
                ffn_out,
                ffn_dynamic,
                self.ffn_conv_base,
                side=1,
                n_blocks=n_blocks,
                block_size=block_size,
                group_size=self.geometry.conv_group_size,
            )
        return residual + ffn_out

    def feed_forward(
        self,
        residual: Tensor,
        n_blocks: int,
        block_size: int,
        update: BinaryUpdate | None = None,
    ) -> Tensor:
        norm, ffn_dynamic = self.prepare_ffn_input(residual, n_blocks, block_size)
        if (
            isinstance(self.gate, Projection)
            and isinstance(self.up, Projection)
            and self.gate.log_gain is self.up.log_gain
            and self.gate.log_clip is self.up.log_clip
            and self.gate.bits == self.up.bits
            and self.up.recorded is None
            and (self.up.statistics is None or self.gate.statistics is not None)
        ):
            if self.gate.recorded is not None:
                self.gate.recorded.append(norm.detach())
            codes, rounded, step, stats = self.gate._quantize_detail(norm, update)
            if self.up.statistics is not None and stats is not None:
                self.up.statistics.add_(stats.to(self.up.statistics.dtype))
                self.up.observed += norm.numel()
            gated = F.silu(
                self.gate._project_quantized(codes, rounded, step, update)
            ) * self.up._project_quantized(codes, rounded, step, update)
        else:
            gated = F.silu(_project(self.gate, norm, update)) * _project(self.up, norm, update)
        ffn_out = _project(self.down, gated, update)
        return self.finish_ffn_output(residual, ffn_out, ffn_dynamic, n_blocks, block_size)

    def group(
        self,
        state: Tensor,
        context: tuple[Tensor, Tensor],
        positions: Tensor,
        allowed: Tensor,
        slot_allowed: Tensor | None,
        update: BinaryUpdate | None = None,
        rope_tables: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        residual = self.attend(
            state, context, positions, allowed, slot_allowed, update, rope_tables
        )
        return self.feed_forward(residual, int(positions.shape[0]), int(positions.shape[1]), update)


class DFlash2Control(nn.Module):
    tok_embd: Tensor
    lm_head: Tensor
    selector_predecessor: Tensor | None
    selector_successor: Tensor | None

    def __init__(
        self,
        tensors: dict[str, Tensor],
        tok_embd: Tensor,
        lm_head: Tensor,
        mask: int,
        geometry: DFlash2Geometry | None = None,
        plain: bool = False,
        features: Features | None = None,
        gate_up_bits: int = 8,
        vocab_dtype: torch.dtype = torch.float32,
        ffn_factory: FeedForwardFactory | None = None,
        borrow_tables: bool = False,
    ) -> None:
        super().__init__()
        cfg = DFlash2Geometry.glimmer_official() if geometry is None else geometry
        if plain and features is not None and features != Features():
            raise ValueError("plain feed-forward tables do not use binary feature switches")
        if gate_up_bits not in (4, 8):
            raise ValueError("gate_up_bits must be 4 or 8")
        if plain and gate_up_bits != 4:
            raise ValueError("plain feed-forward tables use gate_up_bits=4 sentinel")
        if vocab_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("vocab_dtype must be float32 or bfloat16")
        if (
            tok_embd.ndim != 2
            or lm_head.ndim != 2
            or tok_embd.shape != lm_head.shape
            or tok_embd.shape[1] != cfg.hidden
            or type(mask) is not int
            or not 0 <= mask < tok_embd.shape[0]
            or not bool(torch.isfinite(tok_embd).all())
            or not bool(torch.isfinite(lm_head).all())
        ):
            raise ValueError("invalid frozen target embedding/head geometry or mask")
        if cfg.tie_word_embeddings and not torch.equal(tok_embd.float(), lm_head.float()):
            raise ValueError("tie_word_embeddings=True requires matching tok_embd and lm_head")

        self.geometry = cfg
        self.plain = plain
        self.gate_up_bits = gate_up_bits
        self.features = Features() if features is None else features
        self.mask = mask
        self.source_sha256: str | None = None
        self.baseline_sha256: str | None = None
        self.target_tables_sha256: str | None = None
        self._gguf_metadata: tuple[tuple[str, object, int, int | None], ...] = ()
        self._gguf_raw_metadata: tuple[tuple[str, bytes], ...] = ()
        self.native_codes: tuple[tuple[str, tuple[int, ...], str, bytes], ...] = ()
        self.feed_forward_types: tuple[tuple[str, str], ...] = ()

        for name, source in (("tok_embd", tok_embd), ("lm_head", lm_head)):
            table = source.detach().to(vocab_dtype)
            self.register_buffer(name, table if borrow_tables else table.clone())

        self.fusion = Table(tensors["fc.weight"])
        self.encoder_norm = nn.Parameter(tensors["enc.output_norm.weight"].float().clone())
        self.output_norm = nn.Parameter(tensors["output_norm.weight"].float().clone())

        if cfg.has_selector:
            self.register_buffer(
                "selector_predecessor",
                tensors["selector_predecessor.weight"].detach().float().clone(),
            )
            self.register_buffer(
                "selector_successor",
                tensors["selector_successor.weight"].detach().float().clone(),
            )
            self.selector_hidden: Table | None = Table(tensors["selector_hidden.weight"])
        else:
            self.register_buffer("selector_predecessor", None)
            self.register_buffer("selector_successor", None)
            self.selector_hidden = None

        self.blocks = nn.ModuleList(
            [
                DFlash2Layer(tensors, f"blk.{i}.", cfg, plain, gate_up_bits, ffn_factory)
                for i in range(cfg.layers)
            ]
        )
        if not plain:
            self.apply_features(self.features)

    @property
    def vocabulary(self) -> Tensor:
        # Alias for compatibility with bitdraft.train.trainer.Telemetry (device queries).
        return self.lm_head

    @property
    def vocab_size(self) -> int:
        return int(self.lm_head.shape[0])

    @property
    def gguf_metadata(self) -> tuple[tuple[str, object, int, int | None], ...]:
        if self._gguf_raw_metadata:
            return tuple(decode_raw_kv(key, raw_kv) for key, raw_kv in self._gguf_raw_metadata)
        return self._gguf_metadata

    @gguf_metadata.setter
    def gguf_metadata(self, value: tuple[tuple[str, object, int, int | None], ...]) -> None:
        self._gguf_metadata = value
        self._gguf_raw_metadata = ()

    @property
    def gguf_raw_metadata(self) -> tuple[tuple[str, bytes], ...]:
        return self._gguf_raw_metadata

    @gguf_raw_metadata.setter
    def gguf_raw_metadata(self, value: tuple[tuple[str, bytes], ...]) -> None:
        self._gguf_raw_metadata = value
        self._gguf_metadata = ()

    def apply_features(self, features: Features) -> None:
        if self.plain:
            raise ValueError("plain feed-forward tables do not use binary feature switches")
        self.features = features
        for group in FEATURE_ATTRIBUTES:
            trainable = group not in features.untrained
            for parameter in feature_parameters(self, group):
                parameter.requires_grad_(trainable)
        self.verify_features()

    def verify_features(self) -> None:
        if self.plain:
            return
        for group in self.features.untrained:
            for parameter in feature_parameters(self, group):
                if parameter.requires_grad:
                    raise ValueError("an untrained feature parameter requires gradients")
                if group in self.features.off and bool((parameter != 0).any()):
                    raise ValueError(group + " is off but its parameters are not at identity")

    def block(self, slots: int | None) -> int:
        size = self.geometry.slots if slots is None else slots
        if type(size) is not int or not 1 <= size <= self.geometry.slots:
            raise ValueError("block size must be between 1 and model slots")
        return size

    def scores(self, hidden: Tensor, *, apply_softcap: bool = True) -> Tensor:
        logits = F.linear(hidden.to(self.lm_head.dtype), self.lm_head).float()
        if self.geometry.logit_scale != 0.0:
            logits = logits * self.geometry.logit_scale
        if apply_softcap and self.geometry.final_logit_softcapping > 0.0:
            cap = self.geometry.final_logit_softcapping
            logits = cap * torch.tanh(logits / cap)
        return logits

    def group_hidden(
        self,
        features: Tensor,
        tokens: tuple[int, ...],
        anchors: tuple[int, ...],
        slots: int | None = None,
        fused: bool = False,
        update: BinaryUpdate | None = None,
        *,
        history: int | None = None,
        sinks: int = 0,
        full_history_layers: tuple[int, ...] = (),
    ) -> Tensor:
        cfg = self.geometry
        if (
            not anchors
            or any(type(a) is not int or not 0 <= a < len(tokens) for a in anchors)
            or features.ndim != 2
            or features.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or features.shape != (len(tokens), cfg.hidden if fused else cfg.taps * cfg.hidden)
            or any(type(t) is not int or not 0 <= t < self.vocab_size for t in tokens)
        ):
            raise ValueError("invalid DFlash2 model inputs")
        size = self.block(slots)
        device = self.tok_embd.device
        starts = torch.tensor(anchors, device=device)
        offsets = torch.arange(size, device=device)
        positions = starts[:, None] + offsets[None, :]
        last = max(anchors)
        context_positions = torch.arange(last, device=device)
        identifiers = torch.full((len(anchors), size), self.mask, device=device)
        identifiers[:, 0] = torch.tensor([tokens[anchor] for anchor in anchors], device=device)
        state = F.embedding(identifiers.reshape(-1), self.tok_embd).float()
        values = features[:last].to(device).float()
        encoded = rms(
            values if fused else self.fusion.forward(values), self.encoder_norm, cfg.epsilon
        )
        visible = context_positions[None, None, :] < starts[:, None, None]
        causal = visible
        if full_history_layers and (
            history is None
            or any(type(i) is not int or not 0 <= i < cfg.layers for i in full_history_layers)
            or len(set(full_history_layers)) != len(full_history_layers)
        ):
            raise ValueError("invalid full history layers")
        if history is not None:
            if type(history) is not int or history < 0 or type(sinks) is not int or sinks < 0:
                raise ValueError("invalid diagnostic history")
            visible = visible & (
                (context_positions >= starts[:, None, None] - history) | (context_positions < sinks)
            )
        elif sinks:
            raise ValueError("sinks require bounded history")
        window = (positions[:, :, None] - context_positions[None, None, :]).abs() < cfg.window
        local = visible & window
        slot_local = (offsets[:, None] - offsets[None, :]).abs() < cfg.window
        ctx_rope = _rope_tables(context_positions, cfg.head_dim, cfg.theta)
        blk_rope = _rope_tables(positions.reshape(-1), cfg.head_dim, cfg.theta)
        ctx_start = max(0, min(anchors) - cfg.window + 1)
        recording = any(getattr(m, "recorded", None) is not None for m in self.modules())
        if ctx_start > 0 and not recording:
            local_encoded = encoded[ctx_start:]
            local_positions = context_positions[ctx_start:]
            local_rope = (ctx_rope[0][ctx_start:], ctx_rope[1][ctx_start:])
            local_mask = local[:, :, ctx_start:]
        else:
            ctx_start = 0
            local_encoded = encoded
            local_positions = context_positions
            local_rope = ctx_rope
            local_mask = local

        for index, module in enumerate(self.blocks):
            block = cast(DFlash2Layer, module)
            use_swa = cfg.swa_pattern[index]
            allowed = local_mask if use_swa else visible
            if index in full_history_layers:
                allowed = causal
                if use_swa:
                    allowed = (causal & window)[:, :, ctx_start:]
            state = block.group(
                state,
                block.context(
                    local_encoded if use_swa else encoded,
                    local_positions if use_swa else context_positions,
                    update,
                    local_rope if use_swa else ctx_rope,
                ),
                positions,
                allowed,
                slot_local if use_swa else None,
                update,
                blk_rope,
            )
        return rms(state, self.output_norm, cfg.epsilon).view(len(anchors), size, cfg.hidden)

    def selector_lattice(
        self,
        hidden: Tensor,
        anchor_tokens: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        # Exact match to upstream llama.cpp src/models/dflash2.cpp:build_dflash2_selector.
        cfg = self.geometry
        predecessor = self.selector_predecessor
        successor = self.selector_successor
        if (
            not cfg.has_selector
            or predecessor is None
            or successor is None
            or self.selector_hidden is None
        ):
            raise ValueError("model does not have a DFlash2 candidate selector")
        n_blocks, block_size, n_embd = (
            int(hidden.shape[0]),
            int(hidden.shape[1]),
            int(hidden.shape[2]),
        )
        if anchor_tokens.shape != (n_blocks,) or n_embd != cfg.hidden:
            raise ValueError("invalid selector_lattice inputs")
        top_k = cfg.selector_top_k
        rank = cfg.selector_rank
        row_used = top_k + top_k * top_k

        logits = self.scores(hidden, apply_softcap=not cfg.selector_softcap_after_correction)
        unary, candidates = torch.topk(logits, k=top_k, dim=-1)
        gate = self.selector_hidden.forward(hidden.reshape(-1, n_embd)).view(
            n_blocks, block_size, rank
        )

        scores_out = torch.zeros(
            (n_blocks, block_size, top_k, top_k), dtype=torch.float32, device=hidden.device
        )
        packed = torch.zeros(
            (n_blocks, block_size, n_embd), dtype=torch.float32, device=hidden.device
        )

        def score_positions(pos_slice: slice, pred_ids: Tensor) -> Tensor:
            cand_run = candidates[:, pos_slice, :]  # [B, P, K]
            unary_run = unary[:, pos_slice, :]  # [B, P, K]
            gate_run = gate[:, pos_slice, :]  # [B, P, R]
            succ = F.embedding(cand_run, successor)  # [B, P, K, R]
            pred = F.embedding(pred_ids, predecessor)  # [B, P, n_pred, R]
            cond = pred * gate_run.unsqueeze(2)  # [B, P, n_pred, R]
            sc = torch.matmul(cond, succ.transpose(-1, -2))  # [B, P, n_pred, K]
            if sc.shape[2] == 1:
                sc = sc.expand(-1, -1, top_k, -1)
            sc = sc + unary_run.unsqueeze(2)
            if cfg.selector_softcap_after_correction and cfg.final_logit_softcapping > 0.0:
                cap = cfg.final_logit_softcapping
                sc = cap * torch.tanh(sc / cap)
            return sc

        if block_size > 1:
            sc1 = score_positions(slice(1, 2), anchor_tokens.view(n_blocks, 1, 1))
            scores_out[:, 1:2] = sc1
            row1 = torch.cat(
                (candidates[:, 1:2].float(), sc1.reshape(n_blocks, 1, top_k * top_k)), dim=-1
            )
            packed[:, 1:2, :row_used] = row1
        if block_size > 2:
            sc_rest = score_positions(slice(2, block_size), candidates[:, 1 : block_size - 1, :])
            scores_out[:, 2:block_size] = sc_rest
            row_rest = torch.cat(
                (
                    candidates[:, 2:block_size].float(),
                    sc_rest.reshape(n_blocks, block_size - 2, top_k * top_k),
                ),
                dim=-1,
            )
            packed[:, 2:block_size, :row_used] = row_rest

        return candidates, scores_out, packed

    def greedy_draft(
        self,
        features: Tensor,
        tokens: tuple[int, ...],
        anchors: tuple[int, ...],
        slots: int | None = None,
        fused: bool = False,
    ) -> list[list[int]]:
        hidden = self.group_hidden(features, tokens, anchors, slots, fused)
        if not self.geometry.has_selector:
            logits = self.scores(hidden)
            return logits[:, 1:, :].argmax(dim=-1).tolist()
        anchor_ids = torch.tensor(
            [tokens[a] for a in anchors], dtype=torch.int64, device=hidden.device
        )
        candidates, scores_out, _ = self.selector_lattice(hidden, anchor_ids)
        return greedy_walk_lattice(candidates, scores_out)

    def forward(
        self,
        features: Tensor,
        tokens: tuple[int, ...],
        anchor: int,
        slots: int | None = None,
        fused: bool = False,
    ) -> Tensor:
        if type(anchor) is not int:
            raise ValueError("invalid model inputs")
        return self.scores(self.group_hidden(features, tokens, (anchor,), slots, fused)[0])

    def named_projections(self) -> list[tuple[str, Projection]]:
        return [
            (f"blocks.{i}.{part}", proj)
            for i, module in enumerate(self.blocks)
            for part, proj in (
                ("gate", cast(DFlash2Layer, module).gate),
                ("up", cast(DFlash2Layer, module).up),
                ("down", cast(DFlash2Layer, module).down),
            )
            if isinstance(proj, Projection)
        ]

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        names = PLAIN_GROUPS if self.plain else PARAMETER_GROUPS
        groups: dict[str, list[nn.Parameter]] = {key: [] for key in names}
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            key = (
                (FEED_FORWARD_GROUP if name.endswith(".operand") else "norm")
                if self.plain
                else PARAMETER_SUFFIXES.get(name.rsplit(".", 1)[-1], "norm")
            )
            groups[key].append(parameter)
        return {key: values for key, values in groups.items() if values}

    def resident_bytes(self) -> tuple[int, int]:
        frozen = sum(v.numel() * v.element_size() for v in self.buffers()) + sum(
            v.numel() * v.element_size() for v in self.parameters() if not v.requires_grad
        )
        trained = sum(v.numel() * v.element_size() for v in self.parameters() if v.requires_grad)
        return frozen, trained


def greedy_walk_lattice(candidates: Tensor, scores: Tensor) -> list[list[int]]:
    # Exact match to common/speculative.cpp:common_speculative_impl_draft_dflash2 greedy walk.
    cand_cpu = candidates.detach().cpu().tolist()
    sc_cpu = scores.detach().cpu().tolist()
    n_blocks = len(cand_cpu)
    block_size = len(cand_cpu[0]) if n_blocks else 0
    drafts: list[list[int]] = []
    for b in range(n_blocks):
        pred_idx = 0
        seq_out: list[int] = []
        for pos in range(1, block_size):
            row = sc_cpu[b][pos][pred_idx]
            best_k = 0
            best_val = row[0]
            for k in range(1, len(row)):
                if row[k] > best_val:
                    best_val = row[k]
                    best_k = k
            pred_idx = best_k
            seq_out.append(int(cand_cpu[b][pos][pred_idx]))
        drafts.append(seq_out)
    return drafts
