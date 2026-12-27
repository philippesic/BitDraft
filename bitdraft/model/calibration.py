import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import torch
from torch import Tensor
from torch.nn import functional as functional

from bitdraft.config import Features, Sample
from bitdraft.io import Record, canonical_json, sha256_bytes
from bitdraft.model.w1m import W1M, Layer, Projection
from bitdraft.model.weights import ArrayLike

BOUND_CANDIDATES = 240
BOUND_DECADES = 3.0
TRUST_MULTIPLE = 16.0


@dataclass(frozen=True)
class SampledSequence:
    identity: str
    features: Tensor
    tokens: tuple[int, ...]
    anchors: tuple[int, ...]
    fused: bool
    key: str = ""


@dataclass(frozen=True)
class Selection:
    sequences: tuple[SampledSequence, ...]
    record: Record


class CalibrationRow(Protocol):
    @property
    def identity(self) -> str: ...
    @property
    def role(self) -> str: ...
    @property
    def anchors(self) -> tuple[int, ...]: ...
    @property
    def cache_key(self) -> str: ...


class CalibrationCorpus(Protocol):
    @property
    def rows(self) -> Sequence[CalibrationRow]: ...
    @property
    def fused(self) -> bool: ...
    def load_sequence(self, index: int) -> tuple[Tensor, tuple[int, ...]]: ...


def _make_selection(sequences: list[SampledSequence], sample: Sample) -> Selection:
    rows: list[Record] = [
        {"id": s.identity, "capture": s.key or s.identity, "anchors": list(s.anchors)}
        for s in sequences
    ]
    identity: Record = {"sample": sample.encode(), "rows": rows}
    rec: Record = {
        **identity,
        "sequences": len(rows),
        "windows": sum(len(s.anchors) for s in sequences),
        "sha256": sha256_bytes(canonical_json(identity)),
        "role": "train",
    }
    return Selection(tuple(sequences), rec)


def _sample_anchors(
    anchors: tuple[int, ...], count: int, generator: random.Random
) -> tuple[int, ...]:
    positions = sorted(generator.sample(range(len(anchors)), min(count, len(anchors))))
    return tuple(anchors[position] for position in positions)


def select(corpus: CalibrationCorpus, sample: Sample, byte_budget: int | None = None) -> Selection:
    if any(row.role != "train" for row in corpus.rows):
        raise ValueError("calibration requires TRAIN sequences only")
    generator = random.Random(sample.seed)
    eligible = [index for index, row in enumerate(corpus.rows) if row.anchors]
    if not eligible:
        raise ValueError("calibration corpus has no supervised windows")
    sequences: list[SampledSequence] = []
    loaded = 0
    for index in sorted(generator.sample(eligible, min(sample.sequences, len(eligible)))):
        row = corpus.rows[index]
        anchors = _sample_anchors(row.anchors, sample.windows, generator)
        raw_features, raw_tokens = corpus.load_sequence(index)
        end = max(anchors) + 1
        features = raw_features[:end].clone()
        loaded += features.numel() * features.element_size()
        if byte_budget is not None and loaded > byte_budget // 4:
            raise ValueError("calibration sample features exceed a quarter of the memory budget")
        sequences.append(
            SampledSequence(
                row.identity, features, raw_tokens[:end], anchors, corpus.fused, row.cache_key
            )
        )
    return _make_selection(sequences, sample)


def _select_sequences(items: Sequence[SampledSequence], sample: Sample | None) -> Selection:
    eligible = [index for index, item in enumerate(items) if item.anchors]
    if not eligible:
        raise ValueError("calibration requires at least one TRAIN sequence with anchors")
    if sample is None:
        chosen = [items[index] for index in eligible]
        return _make_selection(
            chosen, Sample(len(chosen), max(len(item.anchors) for item in chosen), 0)
        )
    generator = random.Random(sample.seed)
    chosen = []
    for index in sorted(generator.sample(eligible, min(sample.sequences, len(eligible)))):
        item = items[index]
        anchors = _sample_anchors(item.anchors, sample.windows, generator)
        end = max(anchors) + 1
        chosen.append(
            SampledSequence(
                item.identity,
                item.features[:end].clone(),
                item.tokens[:end],
                anchors,
                item.fused,
                item.key,
            )
        )
    return _make_selection(chosen, sample)


def _rounding_delta(gained: Tensor, bound: Tensor, maximum: int) -> Tensor:
    clipped = torch.maximum(torch.minimum(gained, bound), -bound)
    rounded = (clipped * (maximum / bound)).round().clamp(-maximum, maximum)
    return rounded * (bound / maximum) - gained


def rounding_error(gained: Tensor, bound: Tensor, maximum: int, tables: Tensor) -> Tensor:
    difference = _rounding_delta(gained, bound, maximum).reshape(-1, gained.shape[-1])
    return functional.linear(difference, tables).double().square().sum()


def _bounds(peak: float) -> list[float]:
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError("calibration inputs must be finite and not all zero")
    return [
        peak * math.pow(10.0, BOUND_DECADES * (index / BOUND_CANDIDATES - 1.0))
        for index in range(BOUND_CANDIDATES + 1)
    ]


def _device_bound(projection: Projection, inputs: Sequence[Tensor], tables: Tensor) -> float:
    flat = torch.cat([value.reshape(-1, value.shape[-1]) for value in inputs])
    gained = flat.float() * projection.log_gain.detach().exp()
    candidates = _bounds(float(gained.abs().max()))
    bounds = gained.new_tensor(candidates).reshape(-1, 1, 1)
    batch = max(1, min(32, 8_000_000 // (gained.shape[0] * max(tables.shape))))
    errors = []
    for bound in bounds.split(batch):
        delta = _rounding_delta(gained, bound, projection.maximum)
        errors.append(functional.linear(delta, tables).double().square().sum((1, 2)))
    scores = torch.cat(errors)
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("nonfinite calibration error")
    return candidates[int(scores.argmin())]


def choose_bound(projection: Projection, inputs: Sequence[Tensor], tables: Tensor) -> float:
    gain = projection.log_gain.detach().exp()
    gained = [value.float() * gain for value in inputs]
    candidates = _bounds(max(float(value.abs().max()) for value in gained))
    device = gained[0].device
    errors = [
        float(
            sum(
                rounding_error(
                    value,
                    torch.tensor(c, dtype=torch.float32, device=device),
                    projection.maximum,
                    tables,
                )
                for value in gained
            )
        )
        for c in candidates
    ]
    return candidates[errors.index(min(errors))]


def fit_rows(
    projection: Projection, inputs: Sequence[Tensor], source: Tensor, fit_midpoint: bool
) -> Record:
    signs = torch.where(projection.latent_sign.detach() >= 0, 1.0, -1.0)
    zero = torch.zeros(source.shape[0], dtype=torch.float64, device=source.device)
    aa, ac, cc, ay, cy = zero, zero, zero, zero, zero
    target = torch.zeros((), dtype=torch.float64, device=source.device)
    for value in inputs:
        codes, step = projection.quantize(value)
        flat = (codes * step).detach().reshape(-1, value.shape[-1])
        expected = functional.linear(flat, source).double()
        product = functional.linear(flat, signs).double()
        total = flat.sum(-1, keepdim=True).double()
        aa = aa + product.square().sum(0)
        ac = ac + (product * total).sum(0)
        cc = cc + total.square().sum()
        ay = ay + (product * expected).sum(0)
        cy = cy + (total * expected).sum(0)
        target = target + expected.square().sum()
    initial = projection.scale.detach().double().clamp_min(0)
    scale = torch.where(aa > 0, ay / torch.where(aa > 0, aa, 1.0), initial)
    midpoint = torch.zeros_like(scale)
    if fit_midpoint:
        determinant = aa * cc - ac.square()
        solvable = determinant > 1e-12 * aa * cc
        safe = torch.where(solvable, determinant, 1.0)
        scale = torch.where(solvable, (ay * cc - ac * cy) / safe, scale)
        midpoint = torch.where(solvable, (aa * cy - ac * ay) / safe, midpoint)
    limit = TRUST_MULTIPLE * initial
    kept = ~torch.isfinite(scale) | (scale <= 0) | (scale > limit)
    scale = torch.where(kept, initial, scale)
    if fit_midpoint:
        refit = (cy - scale * ac) / torch.where(cc > 0, cc, 1.0)
        midpoint = torch.where(kept & (cc > 0), refit, midpoint)
    zeroed = ~torch.isfinite(midpoint) | (midpoint.abs() > limit)
    midpoint = torch.where(zeroed, 0.0, midpoint)
    residual = (
        target
        - 2 * (scale * ay + midpoint * cy).sum()
        + (scale.square() * aa + 2 * scale * midpoint * ac + midpoint.square() * cc).sum()
    )
    with torch.no_grad():
        projection.scale.copy_(scale.float())
        projection.midpoint.copy_(midpoint.float())
    return {
        "relative_residual": float(residual.clamp_min(0) / target) if float(target) > 0 else None,
        "mean_scale": float(scale.mean()),
        "mean_abs_midpoint": float(midpoint.abs().mean()),
        "kept_initial_scale_rows": int(kept.sum()),
        "zeroed_midpoint_rows": int(zeroed.sum()),
    }


def calibrate(
    model: W1M,
    source: CalibrationCorpus | Selection | Sequence[SampledSequence],
    sample: Sample | None = None,
    features: Features | None = None,
    slots: int = 4,
    byte_budget: int | None = None,
    *,
    device_search: bool = False,
) -> Record:
    if isinstance(source, Selection):
        selection = source
    elif isinstance(source, Sequence):
        selection = _select_sequences(source, sample)
    else:
        if sample is None:
            raise ValueError("calibrating from a corpus requires an explicit Sample")
        selection = select(source, sample, byte_budget)
    fit_midpoint = (model.features if features is None else features).midpoint == "learned"
    tables: Record = {}
    search = _device_bound if device_search else choose_bound
    for index, module in enumerate(model.blocks):
        block = cast(Layer, module)
        gate, up, down = block.gate, block.up, block.down
        if not (
            isinstance(gate, Projection)
            and isinstance(up, Projection)
            and isinstance(down, Projection)
        ):
            raise ValueError("calibration needs one-bit feed-forward projections")
        prefix = f"blocks.{index}."
        stages: tuple[tuple[tuple[str, Projection], ...], ...] = (
            ((prefix + "gate", gate), (prefix + "up", up)),
            ((prefix + "down", down),),
        )
        for stage in stages:
            first = stage[0][1]
            first.recorded = []
            try:
                with torch.no_grad():
                    for item in selection.sequences:
                        model.group_hidden(
                            item.features, item.tokens, item.anchors, slots, item.fused
                        )
                inputs = list(first.recorded)
            finally:
                first.recorded = None
            sources = torch.cat([projection.latent_sign.detach() for _, projection in stage])
            bound = search(first, inputs, sources)
            with torch.no_grad():
                first.log_clip.fill_(math.log(bound))
            del sources
            for name, projection in stage:
                fitted = fit_rows(projection, inputs, projection.latent_sign.detach(), fit_midpoint)
                tables[name] = {"clip_bound": float(projection.log_clip.detach().exp()), **fitted}
            del inputs
    digest = hashlib.sha256()
    for name, projection in model.named_projections():
        for part, value in (
            ("scale", projection.scale),
            ("midpoint", projection.midpoint),
            ("log_clip", projection.log_clip),
        ):
            data = value.detach().float().cpu().contiguous()
            digest.update(canonical_json([name, part, [int(d) for d in data.shape]]))
            digest.update(cast(ArrayLike, data.numpy()).tobytes())
    return {
        "sample": selection.record,
        "bound_search": "device" if device_search else "reference",
        "slots": slots,
        "fitted": {
            "clip": "bound minimizing input rounding MSE on a geometric grid",
            "scale": True,
            "midpoint": fit_midpoint,
            "gain": False,
        },
        "values_sha256": digest.hexdigest(),
        "tables": tables,
    }
