import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import torch
from torch import Tensor
from torch.nn import functional as functional

from bitdraft.config import BinaryCalibration, Features, Sample
from bitdraft.io import Record, canonical_json, sha256_bytes
from bitdraft.model.w1m import W1M, Layer, Projection, _rope_tables, rms
from bitdraft.model.weights import ArrayLike

BOUND_CANDIDATES = 240
BOUND_DECADES = 3.0
TRUST_MULTIPLE = 16.0
GPTQ_BLOCKSIZE = 128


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


def _cholesky(matrix: Tensor, *, upper: bool = False) -> Tensor:
    return cast(Tensor, torch.linalg.cholesky(matrix, upper=upper))


def _solve_lower_triangular(lower: Tensor, rhs: Tensor) -> Tensor:
    return cast(Tensor, torch.linalg.solve_triangular(lower, rhs, upper=False))


def _column_abs_gain(weights: Tensor, min_gain: float, max_gain: float) -> Tensor:
    col_abs = weights.detach().float().abs().mean(0)
    median = col_abs.median().clamp_min(1e-12)
    return (col_abs / median).clamp(min_gain, max_gain)


def _fit_rows_target(
    flat: Tensor,
    signs: Tensor,
    expected: Tensor,
    initial_scale: Tensor,
    fit_midpoint: bool,
) -> tuple[Tensor, Tensor, Record]:
    product = functional.linear(flat, signs).double()
    total = flat.sum(-1, keepdim=True).double()
    target_d = expected.double()
    aa = product.square().sum(0)
    ac = (product * total).sum(0)
    cc = total.square().sum()
    ay = (product * target_d).sum(0)
    cy = (total * target_d).sum(0)
    target_energy = target_d.square().sum()
    initial = initial_scale.detach().double().clamp_min(0)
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
        target_energy
        - 2 * (scale * ay + midpoint * cy).sum()
        + (scale.square() * aa + 2 * scale * midpoint * ac + midpoint.square() * cc).sum()
    )
    stats: Record = {
        "relative_residual": float(residual.clamp_min(0) / target_energy)
        if float(target_energy) > 0
        else None,
        "mean_scale": float(scale.mean()),
        "mean_abs_midpoint": float(midpoint.abs().mean()),
        "kept_initial_scale_rows": int(kept.sum()),
        "zeroed_midpoint_rows": int(zeroed.sum()),
    }
    return scale.float(), midpoint.float(), stats


def _gptq_hinv_upper(x_q: Tensor, damp: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n, k = int(x_q.shape[0]), int(x_q.shape[1])
    diag = x_q.float().square().mean(0).double()
    perm = torch.argsort(diag, descending=True)
    invperm = torch.argsort(perm)
    d_perm = diag[perm].float()
    lam = damp * max(float(d_perm.mean()), 1e-8)

    if n < k:
        # Woodbury identity computes H^{-1} via an n x n Cholesky instead of k x k.
        scaled = x_q[:, perm].float() / math.sqrt(float(n))
        gram = (scaled @ scaled.t()).double() / lam
        gram.diagonal().add_(1.0)
        lower_m = _cholesky(gram)
        z = _solve_lower_triangular(lower_m, scaled.double()).float()
        del scaled, gram, lower_m
        hinv = torch.empty((k, k), dtype=torch.float32, device=x_q.device)
        torch.mm(z.t(), z, out=hinv)
        del z
        hinv.mul_(-1.0 / (lam * lam))
        hinv.diagonal().add_(1.0 / lam)
        info = torch.empty((), dtype=torch.int32, device=x_q.device)
        torch.linalg.cholesky_ex(hinv, upper=True, out=(hinv, info))
        if int(info.item()) == 0:
            hinv.triu_()
            return hinv, perm, invperm, d_perm
        del hinv

    xp = x_q[:, perm].double()
    hessian = (xp.t() @ xp) / float(n)
    del xp
    hessian.diagonal().add_(lam)
    lower = _cholesky(hessian)
    del hessian
    inv_d = torch.cholesky_inverse(lower)
    del lower
    hinv = _cholesky(inv_d, upper=True).float()
    del inv_d
    return hinv, perm, invperm, d_perm


def _gptq_multipass(
    w_eff: Tensor,
    x_q: Tensor,
    y_target: Tensor,
    init_scale: Tensor,
    *,
    hinv_pack: tuple[Tensor, Tensor, Tensor, Tensor],
    fit_midpoint: bool,
    passes: int,
    blocksize: int = GPTQ_BLOCKSIZE,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Record]:
    hinv, perm, invperm, d_perm = hinv_pack
    k = int(w_eff.shape[1])
    w_perm0 = w_eff[:, perm].float()
    wt = d_perm.clamp_min(1e-12)
    wt = wt / wt.sum()
    mu = (w_perm0 * wt).sum(1, keepdim=True) if fit_midpoint else torch.zeros_like(w_perm0[:, :1])
    alpha = ((w_perm0 - mu).abs() * wt).sum(1, keepdim=True).clamp_min(1e-8)
    for _ in range(2):
        s_tmp = torch.where(w_perm0 >= mu, 1.0, -1.0)
        ws = (w_perm0 * s_tmp * wt).sum(1, keepdim=True)
        if fit_midpoint:
            sw = (s_tmp * wt).sum(1, keepdim=True)
            ww = (w_perm0 * wt).sum(1, keepdim=True)
            det = (1.0 - sw.square()).clamp_min(1e-8)
            alpha = ((ws - sw * ww) / det).clamp_min(1e-8)
            mu = ww - sw * alpha
        else:
            alpha = ws.clamp_min(1e-8)

    signs = torch.empty_like(w_eff, dtype=torch.float32)
    residual_latents = torch.empty_like(w_eff, dtype=torch.float32)
    fitted_scale = init_scale.float()
    fitted_mid = torch.zeros_like(fitted_scale)
    stats: Record = {}
    for pass_idx in range(passes):
        is_last = pass_idx + 1 == passes
        working = w_perm0.clone()
        s_perm = torch.empty_like(working)
        r_perm = torch.empty_like(working) if is_last else None
        alpha0 = alpha[:, 0]
        mu0 = mu[:, 0]
        eps = (alpha0 * 1e-6).clamp_min(1e-12)
        for i1 in range(0, k, blocksize):
            i2 = min(i1 + blocksize, k)
            cnt = i2 - i1
            w_block = working[:, i1:i2].clone()
            s_block = torch.empty_like(w_block)
            r_block = torch.empty_like(w_block) if is_last else None
            err_block = torch.zeros_like(w_block)
            h_block = hinv[i1:i2, i1:i2]
            for j in range(cnt):
                wc = w_block[:, j]
                dd = h_block[j, j]
                diff = wc - mu0
                sc = torch.where(diff >= 0.0, 1.0, -1.0)
                s_block[:, j] = sc
                if r_block is not None:
                    # Keep residuals strictly away from +-0.0 so bound_latents never flips a sign.
                    r_block[:, j] = torch.where(
                        diff >= 0.0, diff.clamp_min(eps), diff.clamp_max(-eps)
                    )
                qc = alpha0 * sc + mu0
                er = (wc - qc) / dd
                err_block[:, j] = er
                if j + 1 < cnt:
                    w_block[:, j + 1 :] -= er.unsqueeze(1) * h_block[j, j + 1 :].unsqueeze(0)
            s_perm[:, i1:i2] = s_block
            if r_perm is not None and r_block is not None:
                r_perm[:, i1:i2] = r_block
            if i2 < k:
                working[:, i2:] -= err_block @ hinv[i1:i2, i2:]
        signs = s_perm[:, invperm]
        if r_perm is not None:
            residual_latents = r_perm[:, invperm]
        del working, s_perm, r_perm
        fitted_scale, fitted_mid, stats = _fit_rows_target(
            x_q, signs, y_target, init_scale, fit_midpoint
        )
        if not is_last:
            alpha = fitted_scale.unsqueeze(1).clamp_min(1e-8)
            mu = fitted_mid.unsqueeze(1) if fit_midpoint else torch.zeros_like(alpha)
    return signs, residual_latents, fitted_scale, fitted_mid, stats


def _prepare_calibration_streams(
    model: W1M, selection: Selection, slots: int
) -> tuple[
    list[Tensor],
    list[
        tuple[
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            tuple[Tensor, Tensor],
            tuple[Tensor, Tensor],
        ]
    ],
]:
    cfg = model.geometry
    size = model.block(slots)
    device = model.vocabulary.device
    offsets = torch.arange(size, device=device)
    slot_local = (offsets[:, None] - offsets[None, :]).abs() < cfg.window
    states: list[Tensor] = []
    meta: list[
        tuple[
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            tuple[Tensor, Tensor],
            tuple[Tensor, Tensor],
        ]
    ] = []
    for item in selection.sequences:
        starts = torch.tensor(item.anchors, device=device)
        positions = starts[:, None] + offsets[None, :]
        last = max(item.anchors)
        ctx_pos = torch.arange(last, device=device)
        identifiers = torch.full((len(item.anchors), size), model.mask, device=device)
        identifiers[:, 0] = torch.tensor([item.tokens[a] for a in item.anchors], device=device)
        state = functional.embedding(identifiers.reshape(-1), model.vocabulary)
        values = item.features[:last].to(device).float()
        encoded = rms(
            values if item.fused else model.fusion.forward(values),
            model.encoder_norm,
            cfg.epsilon,
        )
        visible = ctx_pos[None, None, :] < starts[:, None, None]
        local = visible & ((positions[:, :, None] - ctx_pos[None, None, :]).abs() < cfg.window)
        ctx_rope = _rope_tables(ctx_pos, cfg.head_dim, cfg.theta)
        blk_rope = _rope_tables(positions.reshape(-1), cfg.head_dim, cfg.theta)
        states.append(state)
        meta.append((encoded, ctx_pos, positions, visible, local, slot_local, ctx_rope, blk_rope))
    return states, meta


def _calibrate_col_gptq(
    model: W1M,
    selection: Selection,
    policy: BinaryCalibration,
    *,
    fit_midpoint: bool,
    slots: int,
    device_search: bool,
) -> Record:
    cfg = model.geometry
    search = _device_bound if device_search else choose_bound
    tables: Record = {}
    with torch.no_grad():
        cal_states, meta = _prepare_calibration_streams(model, selection, slots)
        src_states = [s.clone() for s in cal_states] if policy.match_source_path else None
        for index, module in enumerate(model.blocks):
            block = cast(Layer, module)
            gate, up, down = block.gate, block.up, block.down
            if not (
                isinstance(gate, Projection)
                and isinstance(up, Projection)
                and isinstance(down, Projection)
            ):
                raise ValueError("calibration needs one-bit feed-forward projections")
            final = index == cfg.layers - 1
            cal_res: list[Tensor] = []
            src_res: list[Tensor] | None = [] if src_states is not None else None
            for seq_idx, (
                encoded,
                ctx_pos,
                positions,
                visible,
                local,
                slot_local,
                ctx_rope,
                blk_rope,
            ) in enumerate(meta):
                ctx_start = (
                    0
                    if final or cfg.layers <= 1
                    else max(0, min(selection.sequences[seq_idx].anchors) - cfg.window + 1)
                )
                if ctx_start > 0:
                    ctx_enc = encoded[ctx_start:]
                    ctx_p = ctx_pos[ctx_start:]
                    ctx_r = (ctx_rope[0][ctx_start:], ctx_rope[1][ctx_start:])
                    mask_use = local[:, :, ctx_start:]
                else:
                    ctx_enc = encoded
                    ctx_p = ctx_pos
                    ctx_r = ctx_rope
                    mask_use = visible if final else local
                ctx = block.context(ctx_enc, ctx_p, None, ctx_r)
                slot_use = None if final else slot_local
                cal_res.append(
                    block.attend(
                        cal_states[seq_idx], ctx, positions, mask_use, slot_use, None, blk_rope
                    )
                )
                if src_states is not None and src_res is not None:
                    src_res.append(
                        block.attend(
                            src_states[seq_idx], ctx, positions, mask_use, slot_use, None, blk_rope
                        )
                    )
                del ctx

            wg_orig = gate.latent_sign.detach().float().clone()
            wu_orig = up.latent_sign.detach().float().clone()
            wd_orig = down.latent_sign.detach().float().clone()
            h_cal_list = [rms(r, block.ffn_norm, cfg.epsilon) for r in cal_res]
            x_gu = torch.cat(h_cal_list, dim=0)

            yg_src: Tensor | None = None
            yu_src: Tensor | None = None
            yd_src: Tensor | None = None
            if src_res is not None and src_states is not None:
                x_src = torch.cat([rms(r, block.ffn_norm, cfg.epsilon) for r in src_res], dim=0)
                yg_src = functional.linear(x_src, wg_orig)
                yu_src = functional.linear(x_src, wu_orig)
                yd_src = functional.linear(functional.silu(yg_src) * yu_src, wd_orig)
                offset = 0
                next_src: list[Tensor] = []
                for r in src_res:
                    n_tok = int(r.shape[0])
                    next_src.append(r + yd_src[offset : offset + n_tok])
                    offset += n_tok
                src_states = next_src
                del x_src, src_res

            # Stage 1: gate & up (shared column-abs gain, gain-aware clip, shared Hessian GPTQ)
            w_gu = torch.cat([wg_orig, wu_orig], dim=0)
            g_gu = _column_abs_gain(w_gu, policy.min_gain, policy.max_gain)
            gate.log_gain.copy_(g_gu.log())
            w_gu_eff = w_gu / g_gu
            bound_gu = search(gate, [x_gu], w_gu_eff)
            gate.log_clip.fill_(math.log(bound_gu))
            del w_gu, w_gu_eff

            codes_gu, step_gu = gate.quantize(x_gu)
            x_q_gu = (codes_gu * step_gu).detach()
            hinv_gu = _gptq_hinv_upper(x_q_gu, policy.damp_gate_up)
            prefix = f"blocks.{index}."
            for part_name, proj, w_orig, y_src in (
                (prefix + "gate", gate, wg_orig, yg_src),
                (prefix + "up", up, wu_orig, yu_src),
            ):
                w_eff = w_orig / g_gu
                y_tgt = y_src if y_src is not None else functional.linear(x_gu, w_orig)
                signs, res_latents, sc_fit, mid_fit, stats = _gptq_multipass(
                    w_eff,
                    x_q_gu,
                    y_tgt,
                    w_eff.abs().mean(-1),
                    hinv_pack=hinv_gu,
                    fit_midpoint=fit_midpoint,
                    passes=policy.passes_gate_up,
                )
                flip_share = float(((res_latents >= 0) != (w_orig >= 0)).float().mean())
                proj.latent_sign.copy_(res_latents)
                proj.scale.copy_(sc_fit)
                proj.midpoint.copy_(mid_fit)
                tables[part_name] = {
                    "clip_bound": float(proj.log_clip.detach().exp()),
                    "gain_min": float(g_gu.min()),
                    "gain_max": float(g_gu.max()),
                    "sign_flip_share": flip_share,
                    **stats,
                }
                del w_eff, signs, res_latents
            del hinv_gu, yg_src, yu_src

            # Stage 2: down (using actual quantized gate/up intermediate activations)
            s_xq = x_q_gu.sum(-1, keepdim=True)
            yg_hat = (
                functional.linear(x_q_gu, torch.where(gate.latent_sign >= 0, 1.0, -1.0))
                * gate.scale
                + s_xq * gate.midpoint
            )
            yu_hat = (
                functional.linear(x_q_gu, torch.where(up.latent_sign >= 0, 1.0, -1.0)) * up.scale
                + s_xq * up.midpoint
            )
            x_dn = functional.silu(yg_hat) * yu_hat
            del x_gu, x_q_gu, s_xq, yg_hat, yu_hat, h_cal_list

            g_dn = _column_abs_gain(wd_orig, policy.min_gain, policy.max_gain)
            down.log_gain.copy_(g_dn.log())
            wd_eff = wd_orig / g_dn
            bound_dn = search(down, [x_dn], wd_eff)
            down.log_clip.fill_(math.log(bound_dn))

            codes_dn, step_dn = down.quantize(x_dn)
            x_q_dn = (codes_dn * step_dn).detach()
            hinv_dn = _gptq_hinv_upper(x_q_dn, policy.damp_down)
            y_dn_tgt = yd_src if yd_src is not None else functional.linear(x_dn, wd_orig)
            sd, res_dn, sd_scale, sd_mid, dn_stats = _gptq_multipass(
                wd_eff,
                x_q_dn,
                y_dn_tgt,
                wd_eff.abs().mean(-1),
                hinv_pack=hinv_dn,
                fit_midpoint=fit_midpoint,
                passes=policy.passes_down,
            )
            dn_flip_share = float(((res_dn >= 0) != (wd_orig >= 0)).float().mean())
            down.latent_sign.copy_(res_dn)
            down.scale.copy_(sd_scale)
            down.midpoint.copy_(sd_mid)
            tables[prefix + "down"] = {
                "clip_bound": float(down.log_clip.detach().exp()),
                "gain_min": float(g_dn.min()),
                "gain_max": float(g_dn.max()),
                "sign_flip_share": dn_flip_share,
                **dn_stats,
            }

            yd_hat = (
                functional.linear(x_q_dn, sd) * sd_scale + x_q_dn.sum(-1, keepdim=True) * sd_mid
            )
            offset = 0
            next_cal: list[Tensor] = []
            for r in cal_res:
                n_tok = int(r.shape[0])
                next_cal.append(r + yd_hat[offset : offset + n_tok])
                offset += n_tok
            cal_states = next_cal
            del (
                hinv_dn,
                wd_eff,
                sd,
                res_dn,
                x_dn,
                x_q_dn,
                yd_src,
                yd_hat,
                cal_res,
                wg_orig,
                wu_orig,
                wd_orig,
            )
        del cal_states, src_states, meta
        if model.vocabulary.device.type == "cuda":
            torch.cuda.empty_cache()

    digest = hashlib.sha256()
    for name, projection in model.named_projections():
        for part, value in (
            ("scale", projection.scale),
            ("midpoint", projection.midpoint),
            ("log_clip", projection.log_clip),
            ("log_gain", projection.log_gain),
            ("latent_sign", projection.latent_sign),
        ):
            data = value.detach().float().cpu().contiguous()
            digest.update(canonical_json([name, part, [int(d) for d in data.shape]]))
            digest.update(cast(ArrayLike, data.numpy()).tobytes())
    return {
        "mode": policy.mode,
        "policy": policy.encode(),
        "sample": selection.record,
        "bound_search": "device" if device_search else "reference",
        "slots": slots,
        "fitted": {
            "clip": "bound minimizing gain-scaled input rounding MSE on a geometric grid",
            "scale": True,
            "midpoint": fit_midpoint,
            "gain": "column_abs_ratio",
            "signs": "hessian_gptq",
        },
        "values_sha256": digest.hexdigest(),
        "tables": tables,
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
    policy: BinaryCalibration | None = None,
) -> Record:
    if isinstance(source, Selection):
        selection = source
    elif isinstance(source, Sequence):
        selection = _select_sequences(source, sample)
    else:
        if sample is None:
            raise ValueError("calibrating from a corpus requires an explicit Sample")
        selection = select(source, sample, byte_budget)
    active_features = model.features if features is None else features
    fit_midpoint = active_features.midpoint == "learned"
    if policy is not None and policy.active:
        if active_features.gain == "off":
            raise ValueError("col_gptq calibration requires learned input gains (gain != off)")
        return _calibrate_col_gptq(
            model,
            selection,
            policy,
            fit_midpoint=fit_midpoint,
            slots=slots,
            device_search=device_search,
        )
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
