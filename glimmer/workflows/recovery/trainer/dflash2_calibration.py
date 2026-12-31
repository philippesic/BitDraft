from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import cast

import torch
from torch import Tensor
from torch.nn import functional as F

from bitdraft.config import BinaryCalibration, Features, Sample
from bitdraft.io import Record, canonical_json
from bitdraft.model.calibration import (
    CalibrationCorpus,
    SampledSequence,
    Selection,
    _column_abs_gain,
    _device_bound,
    _gptq_hinv_upper,
    _gptq_multipass,
    _select_sequences,
    choose_bound,
    fit_rows,
    select,
)
from bitdraft.model.w1m import Projection, _rope_tables, rms
from bitdraft.model.weights import ArrayLike

from .dflash2_model import DFlash2Control, DFlash2Layer


def _calibration_digest(model: DFlash2Control, include_latents: bool) -> str:
    digest = hashlib.sha256()
    for name, projection in model.named_projections():
        parts: list[tuple[str, Tensor]] = [
            ("scale", projection.scale),
            ("midpoint", projection.midpoint),
            ("log_clip", projection.log_clip),
            ("log_gain", projection.log_gain),
        ]
        if include_latents:
            parts.append(("latent_sign", projection.latent_sign))
        for part, value in parts:
            data = value.detach().float().cpu().contiguous()
            digest.update(canonical_json([name, part, [int(d) for d in data.shape]]))
            digest.update(cast(ArrayLike, data.numpy()).tobytes())
    return digest.hexdigest()


def _prepare_dflash2_streams(
    model: DFlash2Control, selection: Selection, slots: int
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
            int,
            int,
        ]
    ],
]:
    cfg = model.geometry
    size = model.block(slots)
    device = model.tok_embd.device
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
            int,
            int,
        ]
    ] = []
    for item in selection.sequences:
        starts = torch.tensor(item.anchors, device=device)
        positions = starts[:, None] + offsets[None, :]
        last = max(item.anchors)
        ctx_pos = torch.arange(last, device=device)
        identifiers = torch.full((len(item.anchors), size), model.mask, device=device)
        identifiers[:, 0] = torch.tensor([item.tokens[a] for a in item.anchors], device=device)
        state = F.embedding(identifiers.reshape(-1), model.tok_embd).float()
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
        meta.append(
            (
                encoded,
                ctx_pos,
                positions,
                visible,
                local,
                slot_local,
                ctx_rope,
                blk_rope,
                len(item.anchors),
                size,
            )
        )
    return states, meta


def _calibrate_dflash2_col_gptq(
    model: DFlash2Control,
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
        cal_states, meta = _prepare_dflash2_streams(model, selection, slots)
        src_states = [s.clone() for s in cal_states] if policy.match_source_path else None
        for index, module in enumerate(model.blocks):
            block = cast(DFlash2Layer, module)
            gate, up, down = block.gate, block.up, block.down
            if not (
                isinstance(gate, Projection)
                and isinstance(up, Projection)
                and isinstance(down, Projection)
            ):
                raise ValueError("calibration needs one-bit feed-forward projections")
            use_swa = cfg.swa_pattern[index]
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
                _,
                _,
            ) in enumerate(meta):
                ctx_start = (
                    max(0, min(selection.sequences[seq_idx].anchors) - cfg.window + 1)
                    if use_swa
                    else 0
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
                    mask_use = local if use_swa else visible
                ctx = block.context(ctx_enc, ctx_p, None, ctx_r)
                slot_use = slot_local if use_swa else None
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

            cal_ffn_inputs: list[Tensor] = []
            cal_ffn_dynamics: list[Tensor | None] = []
            for seq_idx, r in enumerate(cal_res):
                n_blk, blk_sz = meta[seq_idx][8], meta[seq_idx][9]
                h_in, dyn = block.prepare_ffn_input(r, n_blk, blk_sz)
                cal_ffn_inputs.append(h_in)
                cal_ffn_dynamics.append(dyn)
            x_gu = torch.cat(cal_ffn_inputs, dim=0)

            yg_src: Tensor | None = None
            yu_src: Tensor | None = None
            yd_src: Tensor | None = None
            if src_res is not None and src_states is not None:
                src_ffn_inputs: list[Tensor] = []
                src_ffn_dynamics: list[Tensor | None] = []
                for seq_idx, r in enumerate(src_res):
                    n_blk, blk_sz = meta[seq_idx][8], meta[seq_idx][9]
                    h_in, dyn = block.prepare_ffn_input(r, n_blk, blk_sz)
                    src_ffn_inputs.append(h_in)
                    src_ffn_dynamics.append(dyn)
                x_src = torch.cat(src_ffn_inputs, dim=0)
                yg_src = F.linear(x_src, wg_orig)
                yu_src = F.linear(x_src, wu_orig)
                yd_src = F.linear(F.silu(yg_src) * yu_src, wd_orig)
                offset = 0
                next_src: list[Tensor] = []
                for seq_idx, r in enumerate(src_res):
                    n_tok = int(r.shape[0])
                    n_blk, blk_sz = meta[seq_idx][8], meta[seq_idx][9]
                    next_src.append(
                        block.finish_ffn_output(
                            r,
                            yd_src[offset : offset + n_tok],
                            src_ffn_dynamics[seq_idx],
                            n_blk,
                            blk_sz,
                        )
                    )
                    offset += n_tok
                src_states = next_src
                del x_src, src_res, src_ffn_inputs, src_ffn_dynamics

            # Stage 1: gate & up (post-ffn_conv_in activations, shared gain/clip/Hessian GPTQ)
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
                y_tgt = y_src if y_src is not None else F.linear(x_gu, w_orig)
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
                F.linear(x_q_gu, torch.where(gate.latent_sign >= 0, 1.0, -1.0)) * gate.scale
                + s_xq * gate.midpoint
            )
            yu_hat = (
                F.linear(x_q_gu, torch.where(up.latent_sign >= 0, 1.0, -1.0)) * up.scale
                + s_xq * up.midpoint
            )
            x_dn = F.silu(yg_hat) * yu_hat
            del x_gu, x_q_gu, s_xq, yg_hat, yu_hat, cal_ffn_inputs

            g_dn = _column_abs_gain(wd_orig, policy.min_gain, policy.max_gain)
            down.log_gain.copy_(g_dn.log())
            wd_eff = wd_orig / g_dn
            bound_dn = search(down, [x_dn], wd_eff)
            down.log_clip.fill_(math.log(bound_dn))

            codes_dn, step_dn = down.quantize(x_dn)
            x_q_dn = (codes_dn * step_dn).detach()
            hinv_dn = _gptq_hinv_upper(x_q_dn, policy.damp_down)
            y_dn_tgt = yd_src if yd_src is not None else F.linear(x_dn, wd_orig)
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

            yd_hat = F.linear(x_q_dn, sd) * sd_scale + x_q_dn.sum(-1, keepdim=True) * sd_mid
            offset = 0
            next_cal: list[Tensor] = []
            for seq_idx, r in enumerate(cal_res):
                n_tok = int(r.shape[0])
                n_blk, blk_sz = meta[seq_idx][8], meta[seq_idx][9]
                next_cal.append(
                    block.finish_ffn_output(
                        r,
                        yd_hat[offset : offset + n_tok],
                        cal_ffn_dynamics[seq_idx],
                        n_blk,
                        blk_sz,
                    )
                )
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
                cal_ffn_dynamics,
                wg_orig,
                wu_orig,
                wd_orig,
            )
        del cal_states, src_states, meta
        if model.tok_embd.device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "mode": policy.mode,
        "policy": policy.encode(),
        "sample": selection.record,
        "bound_search": "device" if device_search else "reference",
        "slots": slots,
        "dflash2_conv_aware": cfg.has_conv,
        "fitted": {
            "clip": "bound minimizing gain-scaled input rounding MSE on a geometric grid",
            "scale": True,
            "midpoint": fit_midpoint,
            "gain": "column_abs_ratio",
            "signs": "hessian_gptq",
        },
        "values_sha256": _calibration_digest(model, include_latents=True),
        "tables": tables,
    }


def calibrate_dflash2(
    model: DFlash2Control,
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
        return _calibrate_dflash2_col_gptq(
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
        block = cast(DFlash2Layer, module)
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

    return {
        "mode": "reference",
        "sample": selection.record,
        "bound_search": "device" if device_search else "reference",
        "slots": slots,
        "dflash2_conv_aware": model.geometry.has_conv,
        "fitted": {
            "clip": "bound minimizing input rounding MSE on a geometric grid",
            "scale": True,
            "midpoint": fit_midpoint,
            "gain": "identity",
            "signs": "source_sign",
        },
        "values_sha256": _calibration_digest(model, include_latents=False),
        "tables": tables,
    }
