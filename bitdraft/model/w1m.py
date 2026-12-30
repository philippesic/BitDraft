import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.autograd.function import FunctionCtx
from torch.nn import functional as functional

from bitdraft.config import FEED_FORWARD_GROUP, PARAMETER_GROUPS, PLAIN_GROUPS, Features
from bitdraft.io import Record, integer, number
from bitdraft.model.binary_update import BinaryUpdate
from bitdraft.model.gguf_io import decode_raw_kv

FEATURE_ATTRIBUTES = {
    "scale": "scale",
    "clip": "log_clip",
    "gain": "log_gain",
    "midpoint": "midpoint",
}
PARAMETER_SUFFIXES = {
    "latent_sign": "sign",
    "scale": "scale",
    "midpoint": "midpoint",
    "log_gain": "gain",
    "log_clip": "clip",
}


@dataclass(frozen=True)
class Geometry:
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

    def __post_init__(self) -> None:
        sizes = (
            self.hidden,
            self.intermediate,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.layers,
            self.slots,
            self.taps,
            self.window,
        )
        if any(type(v) is not int or v < 1 for v in sizes):
            raise ValueError("invalid geometry")
        if self.heads % self.kv_heads or self.head_dim % 2:
            raise ValueError("invalid grouped rotary geometry")
        if (
            not math.isfinite(self.epsilon)
            or self.epsilon <= 0
            or not math.isfinite(self.theta)
            or self.theta <= 0
        ):
            raise ValueError("invalid numerical constants")

    def to_dict(self) -> Record:
        return {
            "hidden": self.hidden,
            "intermediate": self.intermediate,
            "heads": self.heads,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "layers": self.layers,
            "slots": self.slots,
            "taps": self.taps,
            "window": self.window,
            "epsilon": self.epsilon,
            "theta": self.theta,
        }

    @classmethod
    def from_dict(cls, raw: Record | None) -> "Geometry":
        if raw is None:
            return cls()
        d = cls()
        if set(raw) - set(d.to_dict()):
            raise ValueError("unknown geometry fields")
        return cls(
            hidden=integer(raw.get("hidden", d.hidden)),
            intermediate=integer(raw.get("intermediate", d.intermediate)),
            heads=integer(raw.get("heads", d.heads)),
            kv_heads=integer(raw.get("kv_heads", d.kv_heads)),
            head_dim=integer(raw.get("head_dim", d.head_dim)),
            layers=integer(raw.get("layers", d.layers)),
            slots=integer(raw.get("slots", d.slots)),
            taps=integer(raw.get("taps", d.taps)),
            window=integer(raw.get("window", d.window)),
            epsilon=number(raw.get("epsilon", d.epsilon)),
            theta=number(raw.get("theta", d.theta)),
        )


def rms(value: Tensor, weight: Tensor, epsilon: float) -> Tensor:
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon) * weight


def _rope_tables(positions: Tensor, width: int, theta: float) -> tuple[Tensor, Tensor]:
    frequency = torch.full((), theta, dtype=torch.float32, device=positions.device).pow(
        -torch.arange(0, width, 2, dtype=torch.float32, device=positions.device) / width
    )
    angle = positions.float()[:, None] * frequency
    angle = torch.cat((angle, angle), -1)[:, None, :]
    return angle.cos(), angle.sin()


def _apply_rope(value: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = value.shape[-1] // 2
    rotated = torch.cat((-value[..., half:], value[..., :half]), -1)
    return value * cos + rotated * sin


def rope(value: Tensor, positions: Tensor, theta: float) -> Tensor:
    cos, sin = _rope_tables(positions, value.shape[-1], theta)
    return _apply_rope(value, cos, sin)


class _BinaryDot(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        codes: Tensor,
        signs: Tensor,
        dot: Tensor,
        rounded_i8: Tensor,
        master: Tensor | None,
        update: BinaryUpdate | None,
    ) -> Tensor:
        recompute = update is not None and update.recompute and master is not None
        if recompute:
            assert update is not None and master is not None
            update.counts["packs"] += 1
            ctx.save_for_backward(rounded_i8)
            ctx.master = master.detach()  # type: ignore[attr-defined]
            ctx.master_version = master._version  # type: ignore[attr-defined]
        else:
            ctx.save_for_backward(rounded_i8, signs)
            ctx.master = None  # type: ignore[attr-defined]
            ctx.master_version = -1  # type: ignore[attr-defined]
        ctx.recompute = recompute  # type: ignore[attr-defined]
        ctx.update = update  # type: ignore[attr-defined]
        return dot

    @staticmethod
    def backward(
        ctx: FunctionCtx, grad_dot: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None, None, None]:
        recompute = cast(bool, ctx.recompute)  # type: ignore[attr-defined]
        if recompute:
            (codes_i8,) = cast(tuple[Tensor], ctx.saved_tensors)  # type: ignore[attr-defined]
            master = cast(Tensor, ctx.master)  # type: ignore[attr-defined]
            if master._version != cast(int, ctx.master_version):  # type: ignore[attr-defined]
                raise ValueError("rematerialized operand changed")
            cast(BinaryUpdate, ctx.update).counts["recomputed"] += 1  # type: ignore[attr-defined]
            signs = torch.where(master >= 0, 1.0, -1.0)
        else:
            codes_i8, signs = cast(tuple[Tensor, Tensor], ctx.saved_tensors)  # type: ignore[attr-defined]
        need_codes, need_signs = cast(tuple[bool, ...], ctx.needs_input_grad)[:2]  # type: ignore[attr-defined]
        grad_codes = torch.matmul(grad_dot, signs) if need_codes else None
        grad_signs = (
            torch.matmul(
                grad_dot.reshape(-1, grad_dot.shape[-1]).t(),
                codes_i8.to(grad_dot.dtype).reshape(-1, codes_i8.shape[-1]),
            )
            if need_signs
            else None
        )
        return grad_codes, grad_signs, None, None, None, None


class Sign(torch.autograd.Function):
    def __init__(self) -> None:
        raise RuntimeError("Sign cannot be instantiated")

    @staticmethod
    def forward(ctx: FunctionCtx, value: Tensor) -> Tensor:
        ctx.save_for_backward(value)
        return torch.where(value >= 0, 1.0, -1.0)

    @staticmethod
    def backward(ctx: FunctionCtx, gradient: Tensor) -> Tensor:
        (value,) = cast(tuple[Tensor], ctx.saved_tensors)  # type: ignore[attr-defined]
        return gradient * (value.abs() <= 1)


def hard_sign(value: Tensor) -> Tensor:
    if value.dtype != torch.float32:
        raise ValueError("latent signs must be F32")
    return cast(Callable[[Tensor], Tensor], Sign.apply)(value)


def cache_storage(value: Tensor, update: BinaryUpdate | None = None) -> Tensor:
    rounded = value.half().float()
    finite = torch.isfinite(rounded).all()
    if update is not None:
        update.checks.append(finite)
        update.counts["cache"] += 1
    elif not bool(finite):
        raise ValueError("F16 cache storage overflow")
    return value + (rounded - value).detach()


class Table(nn.Module):
    operand: Tensor

    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        self.register_buffer("operand", weight.detach().float().clone())

    def forward(self, value: Tensor) -> Tensor:
        return functional.linear(value, self.operand)


class FeedForwardTable(nn.Module):
    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        self.operand = nn.Parameter(weight.detach().float().clone())

    def forward(self, value: Tensor) -> Tensor:
        return functional.linear(value, self.operand)


class Projection(nn.Module):
    def __init__(self, weight: Tensor, bits: int, gain: nn.Parameter, clip: nn.Parameter) -> None:
        super().__init__()
        if bits not in (4, 8) or weight.ndim != 2 or not bool(torch.isfinite(weight).all()):
            raise ValueError("invalid W1_M projection")
        self.bits = bits
        self.latent_sign = nn.Parameter(weight.detach().float().clone())
        self.scale = nn.Parameter(weight.detach().float().abs().mean(-1))
        self.midpoint = nn.Parameter(torch.zeros(weight.shape[0]))
        self.log_gain = gain
        self.log_clip = clip
        self.statistics: Tensor | None = None
        self.observed = 0
        self.recorded: list[Tensor] | None = None

    @property
    def maximum(self) -> int:
        return (1 << (self.bits - 1)) - 1

    def _quantize_detail(
        self, value: Tensor, update: BinaryUpdate | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        gained = value.float() * self.log_gain.exp()
        finite = torch.isfinite(gained).all()
        if update is not None:
            update.checks.append(finite)
        elif not bool(finite):
            raise ValueError("nonfinite quantizer input")
        bound = self.log_clip.exp()
        valid = torch.isfinite(bound).all() & (bound > 0).all()
        if update is not None:
            update.checks.append(valid)
        elif not bool(valid):
            raise ValueError("invalid learned clipping bound")
        maximum = self.maximum
        clipped = torch.maximum(torch.minimum(gained, bound), -bound)
        normalized = clipped * (maximum / bound)
        rounded = normalized.round().clamp(-maximum, maximum)
        stats: Tensor | None = None
        if self.statistics is not None:
            with torch.no_grad():
                stats = torch.stack(((gained.abs() > bound).sum(), (rounded == 0).sum()))
                self.statistics.add_(stats.to(self.statistics.dtype))
                self.observed += gained.numel()
        return normalized + (rounded - normalized).detach(), rounded, bound / maximum, stats

    def quantize(self, value: Tensor, update: BinaryUpdate | None = None) -> tuple[Tensor, Tensor]:
        codes, _, step, _ = self._quantize_detail(value, update)
        return codes, step

    def _project_quantized(
        self,
        codes: Tensor,
        rounded: Tensor,
        step: Tensor,
        update: BinaryUpdate | None = None,
    ) -> Tensor:
        scale = self.scale.clamp_min(0)
        if update is None:
            signs = hard_sign(self.latent_sign)
            with torch.no_grad():
                dot = functional.linear(codes, signs)
        else:
            signs = update.signs(self.latent_sign, self.maximum)
            with torch.no_grad():
                dot = update.native_dot(codes, signs)
        if not torch.is_grad_enabled():
            return (dot * scale) * step + (codes.sum(-1, keepdim=True) * step) * self.midpoint
        dot_diff = cast(
            Callable[[Tensor, Tensor, Tensor, Tensor, Tensor | None, BinaryUpdate | None], Tensor],
            _BinaryDot.apply,
        )(codes, signs, dot, rounded.detach().to(torch.int8), self.latent_sign, update)
        return (dot_diff * scale) * step + (codes.sum(-1, keepdim=True) * step) * self.midpoint

    def forward(self, value: Tensor, update: BinaryUpdate | None = None) -> Tensor:
        if self.recorded is not None:
            self.recorded.append(value.detach())
        codes, rounded, step, _ = self._quantize_detail(value, update)
        return self._project_quantized(codes, rounded, step, update)


def bound_latents(model: nn.Module, multiple: float) -> None:
    if not math.isfinite(multiple) or multiple <= 0:
        raise ValueError("latent_multiple must be positive and finite")
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, Projection):
                latent = module.latent_sign
                mean = latent.abs().mean(-1, keepdim=True)
                bounded = (latent / torch.where(mean > 0, mean * multiple, 1.0)).clamp(-1, 1)
                if not torch.equal(bounded >= 0, latent >= 0):
                    raise ValueError("bounded latent scale changed a sign")
                latent.copy_(bounded)


def clamp_latents(model: nn.Module) -> None:
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, Projection):
                module.latent_sign.clamp_(-1, 1)


def feature_parameters(model: nn.Module, group: str) -> list[nn.Parameter]:
    attribute = FEATURE_ATTRIBUTES[group]
    found: dict[int, nn.Parameter] = {}
    for module in model.modules():
        if isinstance(module, Projection):
            parameter = cast(nn.Parameter, getattr(module, attribute))
            found[id(parameter)] = parameter
    return list(found.values())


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


class Layer(nn.Module):
    def __init__(
        self,
        tensors: dict[str, Tensor],
        prefix: str,
        geometry: Geometry,
        plain: bool = False,
        gate_up_bits: int = 4,
    ) -> None:
        super().__init__()
        self.geometry = geometry
        self.attn_norm = nn.Parameter(tensors[prefix + "attn_norm.weight"].clone())
        self.q_norm = nn.Parameter(tensors[prefix + "attn_q_norm.weight"].clone())
        self.k_norm = nn.Parameter(tensors[prefix + "attn_k_norm.weight"].clone())
        self.ffn_norm = nn.Parameter(tensors[prefix + "ffn_norm.weight"].clone())
        self.query = Table(tensors[prefix + "attn_q.weight"])
        self.key = Table(tensors[prefix + "attn_k.weight"])
        self.value = Table(tensors[prefix + "attn_v.weight"])
        self.output = Table(tensors[prefix + "attn_output.weight"])
        self.gate: Projection | FeedForwardTable
        self.up: Projection | FeedForwardTable
        self.down: Projection | FeedForwardTable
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
        count, slots, length = positions.shape[0], positions.shape[1], context[0].shape[0]
        groups, heads = cfg.heads // cfg.kv_heads, cfg.kv_heads
        cos, sin = (
            _rope_tables(positions.reshape(-1), cfg.head_dim, cfg.theta)
            if rope_tables is None
            else rope_tables
        )
        norm = rms(state, self.attn_norm, cfg.epsilon)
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
        weights = functional.softmax(torch.cat((context_scores, slot_scores), -1), -1)
        context_weights, slot_weights = weights.split_with_sizes([length, slots], -1)
        attended = torch.matmul(
            context_weights.view(heads, count * groups * slots, length),
            context[1].permute(1, 0, 2),
        ).view(heads, count, groups, slots, cfg.head_dim) + torch.matmul(
            slot_weights.view(heads, count, groups * slots, slots),
            value.view(count, slots, heads, cfg.head_dim).permute(2, 0, 1, 3),
        ).view(heads, count, groups, slots, cfg.head_dim)
        return state + self.output.forward(
            attended.permute(1, 3, 0, 2, 4).reshape(count * slots, -1)
        )

    def feed_forward(self, residual: Tensor, update: BinaryUpdate | None = None) -> Tensor:
        norm = rms(residual, self.ffn_norm, self.geometry.epsilon)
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
            gated = functional.silu(
                self.gate._project_quantized(codes, rounded, step, update)
            ) * self.up._project_quantized(codes, rounded, step, update)
        else:
            gated = functional.silu(_project(self.gate, norm, update)) * _project(
                self.up, norm, update
            )
        return residual + _project(self.down, gated, update)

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
        return self.feed_forward(residual, update)


class W1M(nn.Module):
    vocabulary: Tensor

    def __init__(
        self,
        tensors: dict[str, Tensor],
        vocabulary: Tensor,
        mask: int,
        geometry: Geometry | None = None,
        plain: bool = False,
        features: Features | None = None,
        gate_up_bits: int = 4,
    ) -> None:
        super().__init__()
        cfg = Geometry() if geometry is None else geometry
        if plain and features is not None and features != Features():
            raise ValueError("plain feed-forward tables do not use binary feature switches")
        if gate_up_bits not in (4, 8):
            raise ValueError("gate_up_bits must be 4 or 8")
        if plain and gate_up_bits != 4:
            raise ValueError("plain feed-forward tables do not use binary activation bit widths")
        if (
            vocabulary.ndim != 2
            or vocabulary.shape[1] != cfg.hidden
            or type(mask) is not int
            or not 0 <= mask < vocabulary.shape[0]
            or not bool(torch.isfinite(vocabulary).all())
        ):
            raise ValueError("invalid frozen vocabulary geometry or mask")
        self.geometry = cfg
        self.plain = plain
        self.gate_up_bits = gate_up_bits
        self.features = Features() if features is None else features
        self.mask = mask
        self.source_sha256: str | None = None
        self.baseline_sha256: str | None = None
        self.vocabulary_sha256: str | None = None
        self._gguf_metadata: tuple[tuple[str, object, int, int | None], ...] = ()
        self._gguf_raw_metadata: tuple[tuple[str, bytes], ...] = ()
        self.native_codes: tuple[tuple[str, tuple[int, ...], str, bytes], ...] = ()
        self.feed_forward_types: tuple[tuple[str, str], ...] = ()
        self.register_buffer("vocabulary", vocabulary.detach().float().clone())
        self.fusion = Table(tensors["fc.weight"])
        self.encoder_norm = nn.Parameter(tensors["enc.output_norm.weight"].clone())
        self.output_norm = nn.Parameter(tensors["output_norm.weight"].clone())
        self.blocks = nn.ModuleList(
            [Layer(tensors, f"blk.{i}.", cfg, plain, gate_up_bits) for i in range(cfg.layers)]
        )
        if not plain:
            self.apply_features(self.features)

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

    def scores(self, hidden: Tensor) -> Tensor:
        return functional.linear(hidden, self.vocabulary)

    def group_hidden(
        self,
        features: Tensor,
        tokens: tuple[int, ...],
        anchors: tuple[int, ...],
        slots: int | None = None,
        fused: bool = False,
        update: BinaryUpdate | None = None,
    ) -> Tensor:
        cfg = self.geometry
        if (
            not anchors
            or any(type(a) is not int or not 0 <= a < len(tokens) for a in anchors)
            or features.ndim != 2
            or features.dtype not in (torch.float16, torch.float32)
            or features.shape != (len(tokens), cfg.hidden if fused else cfg.taps * cfg.hidden)
            or any(type(t) is not int or not 0 <= t < self.vocabulary.shape[0] for t in tokens)
        ):
            raise ValueError("invalid model inputs")
        size = self.block(slots)
        device = self.vocabulary.device
        starts = torch.tensor(anchors, device=device)
        offsets = torch.arange(size, device=device)
        positions = starts[:, None] + offsets[None, :]
        last = max(anchors)
        context_positions = torch.arange(last, device=device)
        identifiers = torch.full((len(anchors), size), self.mask, device=device)
        first: list[int] = [tokens[anchor] for anchor in anchors]
        identifiers[:, 0] = torch.tensor(first, device=device)
        state = functional.embedding(identifiers.reshape(-1), self.vocabulary)
        values = features[:last].to(device).float()
        encoded = rms(
            values if fused else self.fusion.forward(values), self.encoder_norm, cfg.epsilon
        )
        visible = context_positions[None, None, :] < starts[:, None, None]
        local = visible & (
            (positions[:, :, None] - context_positions[None, None, :]).abs() < cfg.window
        )
        slot_local = (offsets[:, None] - offsets[None, :]).abs() < cfg.window
        ctx_rope = _rope_tables(context_positions, cfg.head_dim, cfg.theta)
        blk_rope = _rope_tables(positions.reshape(-1), cfg.head_dim, cfg.theta)
        ctx_start = max(0, min(anchors) - cfg.window + 1)
        recording = any(getattr(m, "recorded", None) is not None for m in self.modules())
        if ctx_start > 0 and cfg.layers > 1 and not recording:
            local_encoded = encoded[ctx_start:]
            local_positions = context_positions[ctx_start:]
            local_rope = (ctx_rope[0][ctx_start:], ctx_rope[1][ctx_start:])
            local_mask = local[:, :, ctx_start:]
        else:
            local_encoded = encoded
            local_positions = context_positions
            local_rope = ctx_rope
            local_mask = local
        for index, module in enumerate(self.blocks):
            block = cast(Layer, module)
            final = index == cfg.layers - 1
            state = block.group(
                state,
                block.context(
                    encoded if final else local_encoded,
                    context_positions if final else local_positions,
                    update,
                    ctx_rope if final else local_rope,
                ),
                positions,
                visible if final else local_mask,
                None if final else slot_local,
                update,
                blk_rope,
            )
        return rms(state, self.output_norm, cfg.epsilon).view(len(anchors), size, cfg.hidden)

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
                ("gate", cast(Layer, module).gate),
                ("up", cast(Layer, module).up),
                ("down", cast(Layer, module).down),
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
