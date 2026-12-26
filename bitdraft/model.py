import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, cast

import torch
from torch import Tensor, nn
from torch.autograd.function import FunctionCtx
from torch.nn import functional as functional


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


def rms(value: Tensor, weight: Tensor, epsilon: float) -> Tensor:
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon) * weight


def rope(value: Tensor, positions: Tensor, theta: float) -> Tensor:
    width = value.shape[-1]
    frequency = torch.full((), theta, dtype=torch.float32, device=value.device).pow(
        -torch.arange(0, width, 2, dtype=torch.float32, device=value.device) / width
    )
    angle = positions.float()[:, None] * frequency
    angle = torch.cat((angle, angle), -1)[:, None, :]
    half = width // 2
    rotated = torch.cat((-value[..., half:], value[..., :half]), -1)
    return value * angle.cos() + rotated * angle.sin()


def sign_forward(context: FunctionCtx, value: Tensor) -> Tensor:
    context.save_for_backward(value)
    return torch.where(value >= 0, 1.0, -1.0)


def sign_backward(context: FunctionCtx, gradient: Tensor) -> Tensor:
    (value,) = cast(tuple[Tensor], getattr(context, "saved_tensors"))
    return gradient * (value.abs() <= 1)


def autograd_function(
    name: str,
    forward: Callable[[FunctionCtx, Tensor], Tensor],
    backward: Callable[[FunctionCtx, Tensor], Tensor],
) -> Callable[[Tensor], Tensor]:
    namespace: dict[str, object] = {
        "forward": staticmethod(forward),
        "backward": staticmethod(backward),
    }
    bases: tuple[type, ...] = (cast(type, getattr(torch.autograd, "Function")),)
    return cast(Callable[[Tensor], Tensor], getattr(type(name, bases, namespace), "apply"))


SIGN = autograd_function("Sign", sign_forward, sign_backward)


def soft_ratio(latent: Tensor, scale: Tensor) -> tuple[Tensor, Tensor]:
    positive = (scale > 0)[:, None]
    return latent / torch.where(positive, scale[:, None], 1.0), positive


def soft_forward(context: FunctionCtx, latent: Tensor, scale: Tensor, temperature: float) -> Tensor:
    context.save_for_backward(latent, scale)
    setattr(context, "temperature", temperature)
    ratio, positive = soft_ratio(latent, scale)
    soft = scale[:, None] * torch.tanh(temperature * ratio) / math.tanh(temperature)
    return torch.where(positive, soft, 0.0)


def soft_backward(context: FunctionCtx, gradient: Tensor) -> tuple[Tensor, Tensor, None]:
    latent, scale = cast(tuple[Tensor, Tensor], getattr(context, "saved_tensors"))
    temperature = cast(float, getattr(context, "temperature"))
    ratio, positive = soft_ratio(latent, scale)
    argument = temperature * ratio
    hyperbolic = torch.tanh(argument)
    slope = 1 - hyperbolic.square()
    normalizer = math.tanh(temperature)
    latent_gradient = torch.where(positive, gradient * (temperature * slope / normalizer), 0.0)
    scale_gradient = torch.where(
        positive, gradient * ((hyperbolic - argument * slope) / normalizer), 0.0
    ).sum(-1)
    return latent_gradient, scale_gradient, None


SOFT_NAMESPACE: dict[str, object] = {
    "forward": staticmethod(soft_forward),
    "backward": staticmethod(soft_backward),
}
SOFT = cast(
    Callable[[Tensor, Tensor, float], Tensor],
    getattr(
        type("SoftSign", (cast(type, getattr(torch.autograd, "Function")),), SOFT_NAMESPACE),
        "apply",
    ),
)


def soft_weight(latent: Tensor, scale: Tensor, temperature: float) -> Tensor:
    if (
        latent.ndim != 2
        or scale.shape != latent.shape[:1]
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("soft weights need a matrix, one scale per row and a positive temperature")
    return SOFT(latent, scale, temperature)


def hard_sign(value: Tensor) -> Tensor:
    if value.dtype != torch.float32:
        raise ValueError("latent signs must be F32")
    return SIGN(value)


class DeferredChecks:
    def __init__(self) -> None:
        self.failed: list[Tensor] = []
        self.messages: list[str] = []

    def require(self, valid: Tensor, message: str) -> None:
        self.failed.append(valid.detach().logical_not().reshape(1))
        self.messages.append(message)

    def read(self, *values: Tensor) -> tuple[float, ...]:
        parts = [torch.cat(self.failed).double()] if self.failed else []
        parts.extend(value.detach().double().reshape(1) for value in values)
        measured = cast(list[float], torch.cat(parts).tolist())
        for failed, message in zip(measured, self.messages):
            if failed:
                raise ValueError(message)
        return tuple(measured[len(self.failed) :])


def require(valid: Tensor, message: str, checks: DeferredChecks | None) -> None:
    if checks is not None:
        checks.require(valid, message)
    elif not bool(valid):
        raise ValueError(message)


@contextmanager
def tensor_cores(enabled: bool) -> Iterator[None]:
    matmul = cast(object, torch.backends.cuda.matmul)
    previous = cast(bool, getattr(matmul, "allow_tf32"))
    setattr(matmul, "allow_tf32", enabled or previous)
    try:
        yield
    finally:
        setattr(matmul, "allow_tf32", previous)


def cache_storage(value: Tensor, checks: DeferredChecks | None = None) -> Tensor:
    rounded = value.half().float()
    require(torch.isfinite(rounded).all(), "F16 cache storage overflow", checks)
    return value + (rounded - value).detach()


def q4_k_values(value: Tensor) -> Tensor:
    d, dmin, scale_codes, min_codes, levels = q4_k_parts(value)
    return (d * scale_codes * levels - dmin * min_codes).view_as(value)


def q4_k_parts(value: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    x = value.reshape(-1, 8, 32)
    weights = (x.square().mean(-1, keepdim=True)).sqrt() + x.abs()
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
        error = (weights * (scale * levels + minimum - x).square()).sum(-1, keepdim=True)
        error = torch.where(det > 0, error, torch.full_like(error, torch.inf))
        scales.append(scale)
        minima.append(minimum)
        errors.append(error)
    chosen = torch.cat(errors, -1).argmin(-1, keepdim=True)
    scale = torch.cat(scales, -1).gather(-1, chosen)
    minimum = -torch.cat(minima, -1).gather(-1, chosen)
    scale = torch.where(flat, torch.zeros_like(scale), scale)
    minimum = torch.where(flat, -low, minimum)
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
    return d, dmin, scale_codes, min_codes, levels


def q6_k_values(value: Tensor) -> Tensor:
    d, codes, levels, tiny = q6_k_parts(value)
    result = d * codes * levels
    return torch.where(tiny, torch.zeros_like(result), result).view_as(value)


def q6_k_parts(value: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    x = value.reshape(-1, 16, 16)
    magnitude = x.abs()
    peak = x.gather(-1, magnitude.argmax(-1, keepdim=True))
    empty = magnitude.amax(-1, keepdim=True) < 1e-15
    peak = torch.where(empty, torch.ones_like(peak), peak)
    weights = x.square()
    best_scale = torch.zeros_like(peak)
    best = torch.full_like(peak, -torch.inf)
    steps: tuple[int, ...] = (0, -9, -8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    for step in steps:
        levels = (-(32 + 0.1 * step) / peak * x).round().clamp(-32, 31)
        sum_lx = (weights * x * levels).sum(-1, keepdim=True)
        sum_l2 = (weights * levels.square()).sum(-1, keepdim=True)
        scale = torch.where(sum_l2 > 0, sum_lx / sum_l2.clamp_min(1e-30), torch.zeros_like(sum_l2))
        if step == 0:
            best_scale, best = scale, scale * sum_lx
            continue
        better = (sum_l2 > 0) & (sum_lx.square() > best * sum_l2)
        best_scale = torch.where(better, scale, best_scale)
        best = torch.where(better, scale * sum_lx, best)
    best_scale = torch.where(empty, torch.zeros_like(best_scale), best_scale)
    absolute = best_scale.abs()
    signed = best_scale.gather(1, absolute.argmax(1, keepdim=True))
    tiny = absolute.amax(1, keepdim=True) < 1e-15
    signed = torch.where(tiny, torch.ones_like(signed), signed)
    inverse = -128 / signed
    d = (1 / inverse).half().float()
    codes = (inverse * best_scale).round().clamp_max(127)
    sub = d * codes
    safe = torch.where(sub != 0, sub, torch.ones_like(sub))
    levels = torch.where(sub != 0, (x / safe).round().clamp(-32, 31), torch.zeros_like(x))
    return d, codes, levels, tiny


def k_rounded(value: Tensor, kind: str) -> Tensor:
    with torch.no_grad():
        if kind == "Q4_K":
            rounded = q4_k_values(value.detach())
        elif kind == "Q6_K":
            rounded = q6_k_values(value.detach())
        else:
            raise ValueError("rounding supports Q4_K and Q6_K tables")
    return value + (rounded - value).detach()


class Table(nn.Module):
    operand: Tensor

    def __init__(self, weight: Tensor, trained: bool = False) -> None:
        super().__init__()
        value = weight.detach().float().clone()
        self.rounding: str | None = None
        self.rounded: tuple[int, Tensor] | None = None
        if trained:
            self.operand = nn.Parameter(value)
        else:
            self.register_buffer("operand", value)

    def forward(self, value: Tensor) -> Tensor:
        if self.rounding is None or not isinstance(self.operand, nn.Parameter):
            return functional.linear(value, self.operand)
        address = self.operand.data_ptr()
        if self.rounded is None or self.rounded[0] != address:
            with torch.no_grad():
                offset = k_rounded(self.operand.detach(), self.rounding) - self.operand.detach()
            self.rounded = (address, offset)
        return functional.linear(value, self.operand + self.rounded[1])


class FeedForwardTable(Table):
    def forward(self, value: Tensor, block: int | None = None) -> Tensor:
        return super().forward(value)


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
        self.log_anchor_clip: nn.Parameter | None
        self.register_parameter("log_anchor_clip", None)
        self.temperature: float | None = None
        self.statistics: Tensor | None = None
        self.observed = 0
        self.recorded: list[Tensor] | None = None
        self.checks: DeferredChecks | None = None
        self.single_product = False
        self.tensor_cores = False

    @property
    def maximum(self) -> int:
        return (1 << (self.bits - 1)) - 1

    def bound(self, rows: int, block: int | None) -> Tensor:
        bound = self.log_clip.exp()
        anchor = self.log_anchor_clip
        if anchor is None:
            return bound
        if type(block) is not int or block < 1 or rows % block:
            raise ValueError("per-slot rounding needs whole blocks of slots")
        first = torch.arange(rows, device=bound.device) % block == 0
        return torch.where(first[:, None], anchor.exp(), bound)

    def quantize(self, value: Tensor, block: int | None = None) -> tuple[Tensor, Tensor]:
        gained = value.float() * self.log_gain.exp()
        require(torch.isfinite(gained).all(), "nonfinite quantizer input", self.checks)
        bound = self.bound(value.shape[0], block)
        require(
            torch.isfinite(bound).all() & (bound > 0).all(),
            "invalid learned clipping bound",
            self.checks,
        )
        maximum = self.maximum
        clipped = torch.maximum(torch.minimum(gained, bound), -bound)
        normalized = clipped * (maximum / bound)
        rounded = normalized.round().clamp(-maximum, maximum)
        if self.statistics is not None:
            with torch.no_grad():
                counts = torch.stack(((gained.abs() > bound).sum(), (rounded == 0).sum()))
                self.statistics.add_(counts.to(self.statistics.dtype))
                self.observed += gained.numel()
        codes = normalized + (rounded - normalized).detach()
        return codes, bound / maximum

    def forward(self, value: Tensor, block: int | None = None) -> Tensor:
        if self.recorded is not None:
            self.recorded.append(value.detach())
        codes, step = self.quantize(value, block)
        scale = self.scale.clamp_min(0)
        if self.temperature is not None:
            values = codes * step
            weight = soft_weight(self.latent_sign, scale, self.temperature)
            return functional.linear(values, weight) + values.sum(-1, keepdim=True) * self.midpoint
        signs = hard_sign(self.latent_sign)
        if self.single_product:
            with tensor_cores(self.tensor_cores):
                product = functional.linear(codes, signs)
            return (product * scale) * step + (codes.sum(-1, keepdim=True) * step) * self.midpoint
        native = (functional.linear(codes, signs) * scale) * step + (
            codes.sum(-1, keepdim=True) * step
        ) * self.midpoint
        values = codes * step
        surrogate = (
            functional.linear(values, signs) * scale + values.sum(-1, keepdim=True) * self.midpoint
        )
        return native.detach() + (surrogate - surrogate.detach())


def bound_latents(model: nn.Module, multiple: float) -> None:
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, Projection):
                latent = module.latent_sign
                mean = latent.abs().mean(-1, keepdim=True)
                bounded = (latent / torch.where(mean > 0, mean * multiple, 1.0)).clamp(-1, 1)
                if not torch.equal(bounded >= 0, latent >= 0):
                    raise ValueError("bounded latent scale changed a sign")
                latent.copy_(bounded)


def anchor_bounds(model: nn.Module) -> None:
    created: dict[int, nn.Parameter] = {}
    for module in model.modules():
        if isinstance(module, Projection):
            if module.log_anchor_clip is not None:
                raise ValueError("per-slot rounding is already enabled")
            shared = created.get(id(module.log_clip))
            if shared is None:
                shared = nn.Parameter(module.log_clip.detach().clone())
                shared.requires_grad_(module.log_clip.requires_grad)
                created[id(module.log_clip)] = shared
            module.log_anchor_clip = shared


def slot_rounding(model: nn.Module) -> bool:
    return any(
        isinstance(module, Projection) and module.log_anchor_clip is not None
        for module in model.modules()
    )


def clamp_latents(model: nn.Module) -> None:
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, Projection):
                module.latent_sign.clamp_(-1, 1)


class Layer(nn.Module):
    def __init__(
        self,
        tensors: dict[str, Tensor],
        prefix: str,
        geometry: Geometry,
        trained: bool = False,
        plain: bool = False,
    ) -> None:
        super().__init__()
        self.geometry = geometry
        self.checks: DeferredChecks | None = None
        self.attn_norm = nn.Parameter(tensors[prefix + "attn_norm.weight"].clone())
        self.q_norm = nn.Parameter(tensors[prefix + "attn_q_norm.weight"].clone())
        self.k_norm = nn.Parameter(tensors[prefix + "attn_k_norm.weight"].clone())
        self.ffn_norm = nn.Parameter(tensors[prefix + "ffn_norm.weight"].clone())
        self.query = Table(tensors[prefix + "attn_q.weight"], trained)
        self.key = Table(tensors[prefix + "attn_k.weight"], trained)
        self.value = Table(tensors[prefix + "attn_v.weight"], trained)
        self.output = Table(tensors[prefix + "attn_output.weight"], trained)
        self.gate: Projection | FeedForwardTable
        self.up: Projection | FeedForwardTable
        self.down: Projection | FeedForwardTable
        if plain:
            self.gate = FeedForwardTable(tensors[prefix + "ffn_gate.weight"], True)
            self.up = FeedForwardTable(tensors[prefix + "ffn_up.weight"], True)
            self.down = FeedForwardTable(tensors[prefix + "ffn_down.weight"], True)
            return
        gain = nn.Parameter(torch.zeros(geometry.hidden))
        clip = nn.Parameter(torch.tensor(0.0))
        self.gate = Projection(tensors[prefix + "ffn_gate.weight"], 4, gain, clip)
        self.up = Projection(tensors[prefix + "ffn_up.weight"], 4, gain, clip)
        self.down = Projection(
            tensors[prefix + "ffn_down.weight"],
            8,
            nn.Parameter(torch.zeros(geometry.intermediate)),
            nn.Parameter(torch.tensor(0.0)),
        )

    def context(self, encoded: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        cfg = self.geometry
        key = self.key.forward(encoded).view(-1, cfg.kv_heads, cfg.head_dim)
        value = self.value.forward(encoded).view(-1, cfg.kv_heads, cfg.head_dim)
        key = rope(rms(key, self.k_norm, cfg.epsilon), positions, cfg.theta)
        return cache_storage(key, self.checks), cache_storage(value, self.checks)

    def forward(
        self, state: Tensor, context: tuple[Tensor, Tensor], positions: Tensor, allowed: Tensor
    ) -> Tensor:
        cfg = self.geometry
        norm = rms(state, self.attn_norm, cfg.epsilon)
        query = self.query.forward(norm).view(-1, cfg.heads, cfg.head_dim)
        key = self.key.forward(norm).view(-1, cfg.kv_heads, cfg.head_dim)
        value = self.value.forward(norm).view(-1, cfg.kv_heads, cfg.head_dim)
        query = rope(rms(query, self.q_norm, cfg.epsilon), positions, cfg.theta)
        key = rope(rms(key, self.k_norm, cfg.epsilon), positions, cfg.theta)
        key = torch.cat((context[0], cache_storage(key, self.checks)), 0)
        value = torch.cat((context[1], cache_storage(value, self.checks)), 0)
        slots = positions.shape[0]
        query = query.view(slots, cfg.kv_heads, cfg.heads // cfg.kv_heads, cfg.head_dim)
        scores = torch.einsum("qhgd,khd->hgqk", query, key) / math.sqrt(cfg.head_dim)
        scores = scores.masked_fill(~allowed[None, None], -torch.inf)
        attended = torch.einsum("hgqk,khd->qhgd", functional.softmax(scores, -1), value)
        residual = state + self.output.forward(attended.reshape(slots, -1))
        norm = rms(residual, self.ffn_norm, cfg.epsilon)
        size = state.shape[0]
        return residual + self.down.forward(
            functional.silu(self.gate.forward(norm, size)) * self.up.forward(norm, size), size
        )

    def group(
        self,
        state: Tensor,
        context: tuple[Tensor, Tensor],
        positions: Tensor,
        allowed: Tensor,
        slot_allowed: Tensor | None,
    ) -> Tensor:
        cfg = self.geometry
        count, slots, length = positions.shape[0], positions.shape[1], context[0].shape[0]
        groups, heads = cfg.heads // cfg.kv_heads, cfg.kv_heads
        flat = positions.reshape(-1)
        norm = rms(state, self.attn_norm, cfg.epsilon)
        query = self.query.forward(norm).view(-1, cfg.heads, cfg.head_dim)
        key = self.key.forward(norm).view(-1, heads, cfg.head_dim)
        value = self.value.forward(norm).view(-1, heads, cfg.head_dim)
        query = rope(rms(query, self.q_norm, cfg.epsilon), flat, cfg.theta)
        key = cache_storage(rope(rms(key, self.k_norm, cfg.epsilon), flat, cfg.theta), self.checks)
        value = cache_storage(value, self.checks)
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
        attended = attended.permute(1, 3, 0, 2, 4).reshape(count * slots, -1)
        residual = state + self.output.forward(attended)
        norm = rms(residual, self.ffn_norm, cfg.epsilon)
        return residual + self.down.forward(
            functional.silu(self.gate.forward(norm, slots)) * self.up.forward(norm, slots), slots
        )


class W1M(nn.Module):
    vocabulary: Tensor
    head_index: Tensor
    head_positions: Tensor
    head_values: nn.Parameter

    def __init__(
        self,
        tensors: dict[str, Tensor],
        vocabulary: Tensor,
        mask: int,
        geometry: Geometry = Geometry(),
        trained_tables: bool = False,
        plain_feed_forward: bool = False,
        trained_attention: bool = False,
        head_rows: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self.geometry = geometry
        self.trained_tables = trained_tables
        self.plain_feed_forward = plain_feed_forward
        self.trained_attention = trained_attention
        self.feed_forward_types: tuple[tuple[str, str], ...] = ()
        self.attention_types: tuple[tuple[str, str], ...] = ()
        self.mask = mask
        self.origin: tuple[str, str] | None = None
        self.frozen_format = "Q4_0"
        self.frozen_baseline: str | None = None
        self.parent_frozen_sha256: str | None = None
        self.native_types: tuple[tuple[str, str], ...] = ()
        self.native_codes: tuple[tuple[str, tuple[int, ...], bytes], ...] = ()
        if (
            vocabulary.ndim != 2
            or vocabulary.shape[1] != geometry.hidden
            or type(mask) is not int
            or not 0 <= mask < vocabulary.shape[0]
            or not bool(torch.isfinite(vocabulary).all())
        ):
            raise ValueError("invalid frozen vocabulary geometry or mask")
        self.register_buffer("vocabulary", vocabulary.detach().float().clone())
        self.head_rows = head_rows
        if head_rows:
            if len(set(head_rows)) != len(head_rows) or not all(
                type(row) is int and 0 <= row < vocabulary.shape[0] for row in head_rows
            ):
                raise ValueError("trained vocabulary rows must be distinct token rows")
            rows = torch.tensor(head_rows, dtype=torch.int64)
            positions = torch.full((vocabulary.shape[0],), -1.0)
            positions[rows] = torch.arange(len(head_rows), dtype=torch.float32)
            self.register_buffer("head_index", rows.float())
            self.register_buffer("head_positions", positions)
            self.head_values = nn.Parameter(self.vocabulary[rows].clone())
        self.fusion = Table(tensors["fc.weight"], trained_tables)
        self.encoder_norm = nn.Parameter(tensors["enc.output_norm.weight"].clone())
        self.output_norm = nn.Parameter(tensors["output_norm.weight"].clone())
        self.blocks = nn.ModuleList(
            [
                Layer(
                    tensors,
                    f"blk.{i}.",
                    geometry,
                    trained_tables or trained_attention,
                    plain_feed_forward,
                )
                for i in range(geometry.layers)
            ]
        )

    def check(
        self,
        features: Tensor,
        tokens: tuple[int, ...],
        anchors: tuple[int, ...],
        fused: bool = False,
    ) -> None:
        cfg = self.geometry
        if fused and self.trained_tables:
            raise ValueError("fused inputs require a frozen fusion table")
        if (
            not anchors
            or any(type(anchor) is not int or not 0 <= anchor < len(tokens) for anchor in anchors)
            or features.ndim != 2
            or features.dtype not in (torch.float16, torch.float32)
            or features.shape != (len(tokens), cfg.hidden if fused else cfg.taps * cfg.hidden)
        ):
            raise ValueError("invalid model inputs")
        vocabulary_size = self.vocabulary.shape[0]
        for token in tokens:
            if type(token) is not int or not 0 <= token < vocabulary_size:
                raise ValueError("invalid model inputs")

    def refresh_rounding(self) -> None:
        for module in self.modules():
            if isinstance(module, Table):
                module.rounded = None

    def embed(self, identifiers: Tensor) -> Tensor:
        state = functional.embedding(identifiers, self.vocabulary)
        if not self.head_rows:
            return state
        positions = self.head_positions[identifiers]
        chosen = self.head_values[positions.clamp_min(0).long()]
        return torch.where((positions >= 0)[..., None], chosen, state)

    def scores(self, hidden: Tensor) -> Tensor:
        logits = functional.linear(hidden, self.vocabulary)
        if not self.head_rows:
            return logits
        return logits.index_copy(
            -1, self.head_index.long(), functional.linear(hidden, self.head_values)
        )

    def encode(self, features: Tensor, count: int, fused: bool) -> Tensor:
        values = features[:count].to(self.vocabulary.device).float()
        return rms(
            values if fused else self.fusion.forward(values),
            self.encoder_norm,
            self.geometry.epsilon,
        )

    def block(self, slots: int | None) -> int:
        size = self.geometry.slots if slots is None else slots
        if type(size) is not int or not 1 <= size <= self.geometry.slots:
            raise ValueError("block size must be between one slot and the model's slots")
        return size

    def group_hidden(
        self,
        features: Tensor,
        tokens: tuple[int, ...],
        anchors: tuple[int, ...],
        slots: int | None = None,
        fused: bool = False,
        contexts: tuple[tuple[Tensor, Tensor], ...] | None = None,
    ) -> Tensor:
        self.check(features, tokens, anchors, fused)
        cfg = self.geometry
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
        state = self.embed(identifiers.reshape(-1))
        if contexts is not None and (
            len(contexts) != cfg.layers or any(part[0].shape[0] < last for part in contexts)
        ):
            raise ValueError("precomputed contexts do not cover the anchors")
        given = () if contexts is None else contexts
        encoded = self.encode(features, last, fused) if contexts is None else None
        visible = context_positions[None, None, :] < starts[:, None, None]
        local = visible & (
            (positions[:, :, None] - context_positions[None, None, :]).abs() < cfg.window
        )
        slot_local = (offsets[:, None] - offsets[None, :]).abs() < cfg.window
        for index, module in enumerate(self.blocks):
            block = cast(Layer, module)
            final = index == cfg.layers - 1
            state = block.group(
                state,
                block.context(encoded, context_positions)
                if encoded is not None
                else (given[index][0][:last], given[index][1][:last]),
                positions,
                visible if final else local,
                None if final else slot_local,
            )
        return rms(state, self.output_norm, cfg.epsilon).view(len(anchors), size, cfg.hidden)

    def group_contexts(
        self, features: Tensor, tokens: tuple[int, ...], count: int, fused: bool = False
    ) -> tuple[tuple[Tensor, Tensor], ...]:
        self.check(features, tokens, (count - 1,), fused)
        encoded = self.encode(features, count, fused)
        positions = torch.arange(count, device=self.vocabulary.device)
        return tuple(cast(Layer, module).context(encoded, positions) for module in self.blocks)

    def forward(
        self,
        features: Tensor,
        tokens: tuple[int, ...],
        anchor: int,
        slots: int | None = None,
        fused: bool = False,
    ) -> Tensor:
        cfg = self.geometry
        if type(anchor) is not int:
            raise ValueError("invalid model inputs")
        self.check(features, tokens, (anchor,), fused)
        size = self.block(slots)
        device = self.vocabulary.device
        positions = torch.arange(anchor, anchor + size, device=device)
        context_positions = torch.arange(anchor, device=device)
        identifiers = torch.tensor((tokens[anchor],) + (self.mask,) * (size - 1), device=device)
        state = self.embed(identifiers)
        encoded = self.encode(features, anchor, fused)
        keys = torch.cat((context_positions, positions))
        for index, module in enumerate(self.blocks):
            block = cast(Layer, module)
            allowed = torch.ones((size, anchor + size), dtype=torch.bool, device=device)
            if index < cfg.layers - 1:
                allowed &= (positions[:, None] - keys[None, :]).abs() < cfg.window
            state = block.forward(
                state, block.context(encoded, context_positions), positions, allowed
            )
        return self.scores(rms(state, self.output_norm, cfg.epsilon))


def named_projections(model: W1M) -> list[tuple[str, Projection]]:
    result: list[tuple[str, Projection]] = []
    for index, module in enumerate(model.blocks):
        block = cast(Layer, module)
        for part, projection in (("gate", block.gate), ("up", block.up), ("down", block.down)):
            if isinstance(projection, Projection):
                result.append((f"blocks.{index}.{part}", projection))
    return result
