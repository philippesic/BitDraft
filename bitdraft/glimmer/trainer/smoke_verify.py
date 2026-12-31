#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor

from bitdraft.clock import now
from bitdraft.config import (
    BinaryCalibration,
    BinaryMode,
    CalibrationMode,
    Optimization,
    Sample,
    Schedule,
)
from bitdraft.model.calibration import SampledSequence
from bitdraft.model.w1m import bound_latents
from bitdraft.train.dataset import Capture, Window

from .dflash2_calibration import calibrate_dflash2
from .dflash2_gguf import (
    export_dflash2_plain,
    export_dflash2_w1ax,
    load_dflash2_control,
    reload_dflash2_plain,
    reload_dflash2_w1ax,
)
from .dflash2_model import (
    GLIMMER_MASK_TOKEN_ID,
    GLIMMER_VOCAB_SIZE,
    DFlash2Control,
    DFlash2Geometry,
    dflash2_conv,
    dflash2_shapes,
    greedy_walk_lattice,
)
from .dflash2_trainer import (
    DFlash2TrainConfig,
    DFlash2Trainer,
    SyntheticCorpus,
)
from .synthetic_fixtures import (
    _make_synthetic_corpus,
    make_tiny_dflash2_inputs,
)


def _scalar_dflash2_conv_ref(
    hidden: Tensor,
    dynamic: Tensor,
    base: Tensor,
    side: int,
    *,
    n_blocks: int,
    block_size: int,
    group_size: int,
) -> Tensor:
    # Literal scalar-loop port of upstream llama.cpp src/models/dflash2.cpp:build_dflash2_conv.
    hidden_size = int(hidden.shape[1])
    kernel = int(base.shape[1])
    n_groups = hidden_size // group_size
    h_blk = hidden.reshape(n_blocks, block_size, hidden_size).cpu().numpy()
    d_blk = dynamic.reshape(n_blocks, block_size, 2, kernel, n_groups).cpu().numpy()
    b_np = base.cpu().numpy()
    out = np.zeros_like(h_blk, dtype=np.float32)
    n_taps = min(kernel, block_size)
    for b in range(n_blocks):
        for p in range(block_size):
            for c in range(hidden_size):
                g = c // group_size
                acc = 0.0
                for tap in range(n_taps):
                    src_p = p - tap
                    if src_p < 0:
                        continue
                    w = float(d_blk[b, p, side, tap, g]) + float(b_np[side, tap, c])
                    acc += w * float(h_blk[b, src_p, c])
                out[b, p, c] = acc
    return torch.from_numpy(out.reshape(n_blocks * block_size, hidden_size))


def _scalar_selector_ref(
    model: DFlash2Control, hidden: Tensor, anchor_tokens: Tensor
) -> tuple[Tensor, Tensor, list[list[int]]]:
    cfg = model.geometry
    assert (
        model.selector_predecessor is not None
        and model.selector_successor is not None
        and model.selector_hidden is not None
    )
    n_blocks, block_size, _ = hidden.shape
    top_k = cfg.selector_top_k
    logits = model.scores(hidden, apply_softcap=not cfg.selector_softcap_after_correction)
    unary, candidates = torch.topk(logits, k=top_k, dim=-1)
    gate = (hidden @ model.selector_hidden.operand.t()).cpu().numpy()
    prev_w = model.selector_predecessor.cpu().numpy()
    succ_w = model.selector_successor.cpu().numpy()
    cand_np = candidates.cpu().numpy()
    unary_np = unary.cpu().numpy()
    anc_np = anchor_tokens.cpu().numpy()

    scores = np.zeros((n_blocks, block_size, top_k, top_k), dtype=np.float32)
    drafts: list[list[int]] = []
    for b in range(n_blocks):
        for p in range(1, block_size):
            for r in range(top_k):
                pred_id = int(anc_np[b]) if p == 1 else int(cand_np[b, p - 1, r])
                cond = prev_w[pred_id] * gate[b, p]
                for s in range(top_k):
                    succ_id = int(cand_np[b, p, s])
                    sc = float(np.dot(cond, succ_w[succ_id])) + float(unary_np[b, p, s])
                    if cfg.selector_softcap_after_correction and cfg.final_logit_softcapping > 0.0:
                        cap = cfg.final_logit_softcapping
                        sc = cap * math.tanh(sc / cap)
                    scores[b, p, r, s] = sc
        pred_idx = 0
        seq_draft: list[int] = []
        for p in range(1, block_size):
            pred_idx = int(np.argmax(scores[b, p, pred_idx]))
            seq_draft.append(int(cand_np[b, p, pred_idx]))
        drafts.append(seq_draft)
    return candidates.cpu(), torch.from_numpy(scores), drafts


def check_suite_1_math_parity(device: torch.device, work: Path) -> dict[str, Any]:
    # 1a. dflash2_conv exactness vs scalar C++ reference across block sizes & sides.
    gen = torch.Generator().manual_seed(11)
    max_conv_err = 0.0
    for block_size in (1, 4, 8, 16):
        n_blocks, hidden_size, kernel, group_size = 2, 128, 2, 32
        n_groups = hidden_size // group_size
        hidden = torch.randn((n_blocks * block_size, hidden_size), generator=gen)
        dynamic = torch.randn((n_blocks * block_size, 2 * kernel * n_groups), generator=gen)
        base = torch.randn((2, kernel, hidden_size), generator=gen)
        for side in (0, 1):
            got = dflash2_conv(
                hidden.to(device),
                dynamic.to(device),
                base.to(device),
                side,
                n_blocks=n_blocks,
                block_size=block_size,
                group_size=group_size,
            ).cpu()
            ref = _scalar_dflash2_conv_ref(
                hidden,
                dynamic,
                base,
                side,
                n_blocks=n_blocks,
                block_size=block_size,
                group_size=group_size,
            )
            err = float((got - ref).abs().max())
            max_conv_err = max(max_conv_err, err)
            assert err < 1e-5, (
                f"dflash2_conv mismatch ({err}) at block_size={block_size}, side={side}"
            )

    # 1b. Selector lattice + greedy walk parity for both softcap modes.
    max_sel_err = 0.0
    for post_cap in (False, True):
        cfg = DFlash2Geometry.tiny_synthetic(selector_softcap_after_correction=post_cap)
        inputs = make_tiny_dflash2_inputs(
            work / f"math_postcap_{int(post_cap)}", geometry=cfg, seed=17
        )
        model = load_dflash2_control(
            inputs.source, inputs.baseline, inputs.target_tables, gate_up_bits=8
        ).to(device)
        cap, windows, _ = inputs.corpus.sample(0)
        anchors = tuple(w.anchor for w in windows[:2])
        with torch.no_grad():
            hidden = model.group_hidden(cap.features, cap.tokens, anchors, slots=4, fused=False)
            anchor_ids = torch.tensor(
                [cap.tokens[a] for a in anchors], dtype=torch.int64, device=device
            )
            cands, scores, packed = model.selector_lattice(hidden, anchor_ids)
            drafts = greedy_walk_lattice(cands, scores)
            ref_cands, ref_scores, ref_drafts = _scalar_selector_ref(model, hidden, anchor_ids)
        assert torch.equal(cands.cpu(), ref_cands), "selector top-k candidates mismatch"
        sel_err = float((scores.cpu() - ref_scores).abs().max())
        max_sel_err = max(max_sel_err, sel_err)
        assert sel_err < 1e-5, f"selector lattice score mismatch: {sel_err}"
        assert drafts == ref_drafts, f"greedy walk mismatch: {drafts} != {ref_drafts}"
        # Check packed layout matches dflash2.cpp row_used = top_k + top_k^2, rest zero-padded.
        row_used = cfg.selector_top_k + cfg.selector_top_k * cfg.selector_top_k
        assert bool((packed[:, 0, :] == 0).all()), "position 0 lattice row must be zero"
        assert bool((packed[:, 1:, row_used:] == 0).all()), "lattice trailing padding must be zero"

    # 1c. Untied tok_embd vs lm_head isolation & all-SWA window masking witness.
    cfg_swa = DFlash2Geometry.tiny_synthetic(layers=2, window=8, slots=4)
    inputs_swa = make_tiny_dflash2_inputs(work / "math_swa", geometry=cfg_swa, seed=19)
    model_swa = load_dflash2_control(
        inputs_swa.source, inputs_swa.baseline, inputs_swa.target_tables, gate_up_bits=8
    ).to(device)
    cap, windows, _ = inputs_swa.corpus.sample(0)
    far_anchor = 20
    feats_a = cap.features.clone()
    feats_b = cap.features.clone()
    # Perturb position 0, which is distance 20 >= window=8 from anchor=20 (all layers SWA!).
    feats_b[0] += 5.0
    with torch.no_grad():
        h_a = model_swa.group_hidden(feats_a, cap.tokens, (far_anchor,), slots=4, fused=False)
        h_b = model_swa.group_hidden(feats_b, cap.tokens, (far_anchor,), slots=4, fused=False)
        swa_far_diff = float((h_a - h_b).abs().max())
        # Perturb position 18, distance 2 < window=8 -> MUST change output.
        feats_c = cap.features.clone()
        feats_c[18] += 5.0
        h_c = model_swa.group_hidden(feats_c, cap.tokens, (far_anchor,), slots=4, fused=False)
        swa_near_diff = float((h_a - h_c).abs().max())
    assert swa_far_diff == 0.0, f"all-SWA leaked context beyond window: {swa_far_diff}"
    assert swa_near_diff > 1e-3, f"SWA failed to attend within window: {swa_near_diff}"

    # Verify untied tok_embd vs lm_head: changing lm_head leaves group_hidden bit-exact, changes scores.
    with torch.no_grad():
        s_before = model_swa.scores(h_a)
        orig_lm = model_swa.lm_head.clone()
        model_swa.lm_head.mul_(1.5)
        h_after = model_swa.group_hidden(feats_a, cap.tokens, (far_anchor,), slots=4, fused=False)
        s_after = model_swa.scores(h_after)
        model_swa.lm_head.copy_(orig_lm)
    assert torch.equal(h_a, h_after), (
        "lm_head unexpectedly affected hidden states (should be untied)"
    )
    assert float((s_before - s_after).abs().max()) > 1e-3, "lm_head change had no effect on scores"

    # Verify 5-tap raw vs pre-fused F32 parity.
    with torch.no_grad():
        fused_feats = model_swa.fusion.forward(feats_a.to(device))
        h_fused = model_swa.group_hidden(
            fused_feats, cap.tokens, (far_anchor,), slots=4, fused=True
        )
        fused_diff = float((h_a - h_fused).abs().max())
    assert fused_diff == 0.0, f"raw 5-tap vs pre-fused parity mismatch: {fused_diff}"

    official_shapes = dflash2_shapes(DFlash2Geometry.glimmer_official(), GLIMMER_VOCAB_SIZE)
    for layer in range(5):
        for branch in ("attn", "ffn"):
            assert official_shapes[f"blk.{layer}.{branch}_conv_proj.weight"] == (1664, 6656)
    assert len(official_shapes) == 81, (
        f"expected 81 official DFlash2 tensors, got {len(official_shapes)}"
    )

    return {
        "status": "pass",
        "max_conv_err": max_conv_err,
        "max_selector_err": max_sel_err,
        "all_swa_far_diff": swa_far_diff,
        "all_swa_near_diff": swa_near_diff,
        "raw_vs_fused_diff": fused_diff,
        "official_tensor_count": len(official_shapes),
    }


def _sampled_sequences_from_corpus(corpus: SyntheticCorpus) -> list[SampledSequence]:
    seqs: list[SampledSequence] = []
    for cap, windows, _ in corpus.items:
        seqs.append(
            SampledSequence(
                identity=cap.record_id,
                features=cap.features,
                tokens=cap.tokens,
                anchors=tuple(w.anchor for w in windows),
                fused=cap.fused,
                key=cap.record_id,
            )
        )
    return seqs


def check_suite_2_calibration(device: torch.device, work: Path) -> dict[str, Any]:
    inputs = make_tiny_dflash2_inputs(work / "cal", seed=23)
    seqs = _sampled_sequences_from_corpus(inputs.corpus)
    sample = Sample(sequences=len(seqs), windows=4, seed=7)
    results: dict[str, Any] = {}

    cases: tuple[tuple[CalibrationMode, int], ...] = (
        ("reference", 4),
        ("reference", 8),
        ("col_gptq", 8),
        ("col_gptq", 4),
    )
    for mode, gate_up_bits in cases:
        policy = BinaryCalibration(mode=mode)
        m1 = load_dflash2_control(
            inputs.source,
            inputs.baseline,
            inputs.target_tables,
            gate_up_bits=gate_up_bits,
            latent_multiple=None,
        ).to(device)
        m2 = load_dflash2_control(
            inputs.source,
            inputs.baseline,
            inputs.target_tables,
            gate_up_bits=gate_up_bits,
            latent_multiple=None,
        ).to(device)
        r1 = calibrate_dflash2(m1, seqs, sample=sample, slots=4, device_search=False, policy=policy)
        r2 = calibrate_dflash2(m2, seqs, sample=sample, slots=4, device_search=False, policy=policy)
        assert r1["values_sha256"] == r2["values_sha256"], (
            f"calibration not deterministic for {mode}/A{gate_up_bits}"
        )
        assert r1["dflash2_conv_aware"] is True
        bound_latents(m1, 3.0)
        for _, proj in m1.named_projections():
            assert bool(torch.isfinite(proj.scale).all()) and bool((proj.scale >= 0).all())
            assert bool(torch.isfinite(proj.midpoint).all())
            assert (
                bool(torch.isfinite(proj.latent_sign).all())
                and float(proj.latent_sign.detach().abs().max()) <= 1.0
            )
            assert float(proj.log_clip.detach().exp()) > 0.0

        # Check device_search parity on CUDA (or CPU).
        m3 = load_dflash2_control(
            inputs.source,
            inputs.baseline,
            inputs.target_tables,
            gate_up_bits=gate_up_bits,
            latent_multiple=None,
        ).to(device)
        r3 = calibrate_dflash2(m3, seqs, sample=sample, slots=4, device_search=True, policy=policy)
        tables_r1 = cast(dict[str, dict[str, Any]], r1["tables"])
        tables_r3 = cast(dict[str, dict[str, Any]], r3["tables"])
        max_clip_rel = max(
            abs(tables_r1[k]["clip_bound"] - tables_r3[k]["clip_bound"])
            / max(tables_r1[k]["clip_bound"], 1e-12)
            for k in tables_r1
        )
        assert max_clip_rel < 1e-4, f"device vs reference bound search diverged: {max_clip_rel}"
        mean_res = float(np.mean([tables_r1[k]["relative_residual"] for k in tables_r1]))
        assert 0.0 <= mean_res < 1.0, f"unexpected calibration residual: {mean_res}"
        results[f"{mode}_a{gate_up_bits}"] = {
            "values_sha256": r1["values_sha256"],
            "device_search_exact_sha": r1["values_sha256"] == r3["values_sha256"],
            "max_clip_rel_diff": max_clip_rel,
            "mean_relative_residual": round(mean_res, 6),
        }
    return {"status": "pass", "modes": results}


def _fast_opt(plain: bool = False) -> Optimization:
    if plain:
        return Optimization(
            step_sizes={"norm": 2e-3, "feed_forward": 5e-3},
            schedule=Schedule("cosine", 0, 0, 20),
            latent_multiple=None,
        )
    return Optimization(
        step_sizes={
            "sign": 1e-2,
            "scale": 2e-3,
            "midpoint": 2e-3,
            "gain": 2e-3,
            "clip": 2e-3,
            "norm": 2e-3,
        },
        schedule=Schedule("cosine", 0, 0, 20),
        latent_multiple=3.0,
    )


def check_suite_3_qat_and_controls(
    device: torch.device, work: Path, *, quantizer: Path | None = None
) -> dict[str, Any]:
    inputs = make_tiny_dflash2_inputs(work / "qat", seed=31)
    seqs = _sampled_sequences_from_corpus(inputs.corpus)
    sample = Sample(sequences=len(seqs), windows=4, seed=9)
    summary: dict[str, Any] = {}

    # 3a. Compare reference vs guarded vs recompute on W1_A8 col_gptq + witness counters + loss descent.
    ref_losses: list[float] = []
    ref_params: dict[str, Tensor] = {}
    for binary_mode in ("reference", "guarded", "recompute"):
        torch.manual_seed(123)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(123)
        model = load_dflash2_control(
            inputs.source,
            inputs.baseline,
            inputs.target_tables,
            gate_up_bits=8,
            latent_multiple=None,
        ).to(device)
        calibrate_dflash2(
            model,
            seqs,
            sample=sample,
            slots=4,
            device_search=(device.type == "cuda"),
            policy=BinaryCalibration(mode="col_gptq"),
        )
        bound_latents(model, 3.0)
        init_snapshot = {k: v.detach().clone() for k, v in model.named_parameters()}
        cfg = DFlash2TrainConfig(
            output=work / f"qat_a8_{binary_mode}",
            updates=8,
            slots=4,
            head_rows=32,
            binary_update=binary_mode,
            optimization=_fast_opt(plain=False),
            calibration_policy=BinaryCalibration(mode="col_gptq"),
        )
        trainer = DFlash2Trainer(model, inputs.corpus, cfg)
        res = trainer.train(export_path=cfg.output / "exported.gguf")
        losses = cast(list[float], res["losses"])
        assert all(math.isfinite(x) for x in losses), f"nonfinite loss in {binary_mode}"
        assert losses[-1] < losses[0], (
            f"loss did not decrease in {binary_mode}: {losses[0]} -> {losses[-1]}"
        )

        # Verify every trainable parameter moved.
        moved = sum(
            1
            for k, p in model.named_parameters()
            if p.requires_grad and not torch.equal(p.detach(), init_snapshot[k])
        )
        total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
        assert moved == total_trainable, (
            f"not all params moved ({moved}/{total_trainable}) in {binary_mode}"
        )

        counts = cast(dict[str, int], res["binary_counts"])
        if binary_mode == "reference":
            assert all(v == 0 for v in counts.values()), (
                f"reference mode touched guarded counters: {counts}"
            )
            ref_losses = losses
            ref_params = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
        else:
            assert counts["sign"] > 0 and counts["cache"] > 0 and counts["checks"] > 0
            assert counts["adam"] == 8 and counts["clamps"] == 8
            if device.type == "cuda":
                assert counts["tf32_calls"] > 0, "expected CUDA TF32 integer dot calls"
            if binary_mode == "recompute":
                assert counts["packs"] > 0 and counts["recomputed"] == counts["packs"]
            else:
                assert counts["packs"] == 0 and counts["recomputed"] == 0
            loss_diff = max(abs(a - b) for a, b in zip(losses, ref_losses, strict=True))
            param_diff = max(
                float((model.get_parameter(k).detach().cpu() - ref_params[k]).abs().max())
                for k in ref_params
            )
            assert loss_diff < 1e-4, f"{binary_mode} vs reference loss diff too high: {loss_diff}"
            assert param_diff < 1e-4, (
                f"{binary_mode} vs reference param diff too high: {param_diff}"
            )

        summary[f"w1_a8_{binary_mode}"] = {
            "loss_start": round(losses[0], 5),
            "loss_end": round(losses[-1], 5),
            "moved_params": f"{moved}/{total_trainable}",
            "binary_counts": counts,
            "export_sha256": cast(dict[str, Any], res["export"])["sha256"],
        }

    # 3b. W1_A4 reference calibration fit.
    torch.manual_seed(123)
    m_a4 = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, gate_up_bits=4, latent_multiple=None
    ).to(device)
    calibrate_dflash2(
        m_a4, seqs, sample=sample, slots=4, policy=BinaryCalibration(mode="reference")
    )
    bound_latents(m_a4, 3.0)
    cfg_a4 = DFlash2TrainConfig(
        output=work / "qat_a4_ref",
        updates=6,
        slots=4,
        head_rows=32,
        binary_update="reference",
        optimization=_fast_opt(plain=False),
    )
    res_a4 = DFlash2Trainer(m_a4, inputs.corpus, cfg_a4).train(
        export_path=cfg_a4.output / "exported.gguf"
    )
    losses_a4 = cast(list[float], res_a4["losses"])
    assert losses_a4[-1] < losses_a4[0], "W1_A4 loss did not decrease"
    summary["w1_a4_reference"] = {
        "loss_start": round(losses_a4[0], 5),
        "loss_end": round(losses_a4[-1], 5),
        "export_sha256": cast(dict[str, Any], res_a4["export"])["sha256"],
    }

    # 3c. Plain 4-bit control fit + Q4_K/Q6_K export.
    torch.manual_seed(123)
    m_plain = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, plain=True
    ).to(device)
    cfg_plain = DFlash2TrainConfig(
        output=work / "qat_plain",
        updates=6,
        slots=4,
        head_rows=32,
        binary_update="reference",
        optimization=_fast_opt(plain=True),
    )
    res_plain = DFlash2Trainer(m_plain, inputs.corpus, cfg_plain).train(
        baseline=inputs.baseline,
        quantizer=quantizer or inputs.quantizer,
        export_path=cfg_plain.output / "exported-plain.gguf",
    )
    losses_plain = cast(list[float], res_plain["losses"])
    assert losses_plain[-1] < losses_plain[0], "plain 4-bit control loss did not decrease"
    summary["plain_4bit_control"] = {
        "loss_start": round(losses_plain[0], 5),
        "loss_end": round(losses_plain[-1], 5),
        "export_sha256": cast(dict[str, Any], res_plain["export"])["sha256"],
    }

    # 3d. Multi-piece gradient accumulation parity (piece_limit=2 vs unsplit).
    # Test smooth plain model (< 1e-5 exact) and binary quantized model (< 1e-3, allowing BLAS round() tie flips).
    split_corpus = _make_synthetic_corpus(
        inputs.geometry, inputs.eog, seed=142, slots=4, piece_limit=2
    )
    cap_s, wins_s, pl_s = split_corpus.sample(0)
    assert pl_s == 2 and len(wins_s) > 2

    mp_split = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, plain=True
    ).to(device)
    mp_unsplit = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, plain=True
    ).to(device)
    tp_split = DFlash2Trainer(
        mp_split,
        split_corpus,
        DFlash2TrainConfig(
            output=work / "grad_accum_plain_s", updates=2, slots=4, optimization=_fast_opt(True)
        ),
    )
    tp_unsplit = DFlash2Trainer(
        mp_unsplit,
        split_corpus,
        DFlash2TrainConfig(
            output=work / "grad_accum_plain_u", updates=2, slots=4, optimization=_fast_opt(True)
        ),
    )
    tp_split.optimizer.zero_grad(set_to_none=True)
    lp_s = torch.zeros((), device=device)
    for start in range(0, len(wins_s), pl_s):
        lp_s = lp_s + tp_split.group_loss(cap_s, wins_s[start : start + pl_s], 4, len(wins_s))
    tp_unsplit.optimizer.zero_grad(set_to_none=True)
    lp_u = tp_unsplit.group_loss(cap_s, wins_s, 4, len(wins_s))
    plain_accum_loss_diff = abs(float(lp_s) - float(lp_u))
    plain_accum_grad_diff = max(
        float((p1.grad - p2.grad).abs().max())
        for p1, p2 in zip(mp_split.parameters(), mp_unsplit.parameters(), strict=True)
        if p1.grad is not None and p2.grad is not None
    )
    assert plain_accum_loss_diff < 1e-5 and plain_accum_grad_diff < 1e-5, (
        f"plain grad accum mismatch: loss={plain_accum_loss_diff}, grad={plain_accum_grad_diff}"
    )

    m_split = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, gate_up_bits=8
    ).to(device)
    m_unsplit = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, gate_up_bits=8
    ).to(device)
    t_split = DFlash2Trainer(
        m_split,
        split_corpus,
        DFlash2TrainConfig(
            output=work / "grad_accum_split", updates=2, slots=4, optimization=_fast_opt()
        ),
    )
    t_unsplit = DFlash2Trainer(
        m_unsplit,
        split_corpus,
        DFlash2TrainConfig(
            output=work / "grad_accum_unsplit", updates=2, slots=4, optimization=_fast_opt()
        ),
    )
    t_split.optimizer.zero_grad(set_to_none=True)
    loss_s = torch.zeros((), device=device)
    for start in range(0, len(wins_s), pl_s):
        loss_s = loss_s + t_split.group_loss(cap_s, wins_s[start : start + pl_s], 4, len(wins_s))
    t_unsplit.optimizer.zero_grad(set_to_none=True)
    loss_u = t_unsplit.group_loss(cap_s, wins_s, 4, len(wins_s))
    accum_loss_diff = abs(float(loss_s) - float(loss_u))
    accum_grad_diff = max(
        float((p1.grad - p2.grad).abs().max())
        for p1, p2 in zip(m_split.parameters(), m_unsplit.parameters(), strict=True)
        if p1.grad is not None and p2.grad is not None
    )
    assert accum_loss_diff < 1e-4 and accum_grad_diff < 1e-3, (
        f"binary grad accum mismatch: loss_diff={accum_loss_diff}, grad_diff={accum_grad_diff}"
    )
    t_split.train()
    assert t_split.split_steps == 2 and t_split.max_pieces >= 2
    summary["grad_accum_parity"] = {
        "split_steps": t_split.split_steps,
        "max_pieces": t_split.max_pieces,
        "plain_loss_diff": plain_accum_loss_diff,
        "plain_grad_max_abs_diff": plain_accum_grad_diff,
        "binary_loss_diff": accum_loss_diff,
        "binary_grad_max_abs_diff": accum_grad_diff,
    }

    return {"status": "pass", "fits": summary}


def _resume_worker(device: torch.device, work: Path, checkpoint: Path) -> None:
    inputs = make_tiny_dflash2_inputs(work / "resume_reload", seed=41)
    model = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, gate_up_bits=8, latent_multiple=3.0
    ).to(device)
    config = DFlash2TrainConfig(
        output=work / "resume_p2",
        updates=6,
        slots=4,
        head_rows=32,
        binary_update="guarded" if device.type == "cuda" else "reference",
        optimization=_fast_opt(),
        calibration_policy=BinaryCalibration(mode="col_gptq"),
        parent=checkpoint,
        mode="resume",
    )
    trainer = DFlash2Trainer(model, inputs.corpus, config)
    trainer.restore(checkpoint, mode="resume")
    result = trainer.train(export_path=config.output / "final.gguf")
    (config.output / "p2_result.json").write_text(json.dumps(result), encoding="utf-8")


def check_suite_4_resume_parity(device: torch.device, work: Path) -> dict[str, Any]:
    inputs = make_tiny_dflash2_inputs(work / "resume", seed=41)
    seqs = _sampled_sequences_from_corpus(inputs.corpus)
    sample = Sample(sequences=len(seqs), windows=4, seed=13)
    bmode: BinaryMode = "guarded" if device.type == "cuda" else "reference"

    # Run A: 6 uninterrupted updates.
    torch.manual_seed(777)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(777)
    m_full = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, gate_up_bits=8, latent_multiple=None
    ).to(device)
    calibrate_dflash2(
        m_full,
        seqs,
        sample=sample,
        slots=4,
        device_search=False,
        policy=BinaryCalibration(mode="col_gptq"),
    )
    bound_latents(m_full, 3.0)
    cfg_full = DFlash2TrainConfig(
        output=work / "resume_full",
        updates=6,
        slots=4,
        head_rows=32,
        binary_update=bmode,
        optimization=_fast_opt(plain=False),
        calibration_policy=BinaryCalibration(mode="col_gptq"),
    )
    res_full = DFlash2Trainer(m_full, inputs.corpus, cfg_full).train(
        export_path=work / "resume_full" / "final.gguf"
    )

    # Run B part 1: 3 updates -> checkpoint.
    torch.manual_seed(777)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(777)
    m_p1 = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, gate_up_bits=8, latent_multiple=None
    ).to(device)
    calibrate_dflash2(
        m_p1,
        seqs,
        sample=sample,
        slots=4,
        device_search=False,
        policy=BinaryCalibration(mode="col_gptq"),
    )
    bound_latents(m_p1, 3.0)
    cfg_p1 = DFlash2TrainConfig(
        output=work / "resume_p1",
        updates=3,
        slots=4,
        head_rows=32,
        binary_update=bmode,
        optimization=_fast_opt(plain=False),
        calibration_policy=BinaryCalibration(mode="col_gptq"),
    )
    res_p1 = DFlash2Trainer(m_p1, inputs.corpus, cfg_p1).train()
    ckpt_path = Path(str(res_p1["checkpoint"]))

    # Run B part 2: fresh subprocess resumes from ckpt_path to update 6 and exports GGUF!
    p2_out = work / "resume_p2"
    p2_result_json = p2_out / "p2_result.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "bitdraft.glimmer.trainer.smoke_verify",
            "--device",
            device.type,
            "--resume-worker",
            str(work),
            str(ckpt_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"fresh-process resume failed:\n{completed.stderr}\n{completed.stdout}")
    res_p2 = json.loads(p2_result_json.read_text())

    combined_losses = cast(list[float], res_p1["losses"]) + cast(list[float], res_p2["losses"])
    full_losses = cast(list[float], res_full["losses"])
    assert combined_losses == full_losses, f"resume loss drift: {combined_losses} != {full_losses}"
    full_gguf_sha = cast(dict[str, Any], res_full["export"])["sha256"]
    resumed_gguf_sha = cast(dict[str, Any], res_p2["export"])["sha256"]
    assert full_gguf_sha == resumed_gguf_sha, (
        f"fresh-process resumed GGUF differs: {full_gguf_sha} != {resumed_gguf_sha}"
    )

    # Continue mode (new corpus -> cursor resets to 0, lineage records parent SHA-256).
    m_cont = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, gate_up_bits=8
    ).to(device)
    t_cont = DFlash2Trainer(
        m_cont,
        inputs.alt_corpus,
        DFlash2TrainConfig(
            output=work / "resume_continue",
            updates=5,
            slots=4,
            head_rows=32,
            binary_update=bmode,
            optimization=_fast_opt(plain=False),
            calibration_policy=BinaryCalibration(mode="col_gptq"),
            parent=ckpt_path,
            mode="continue",
        ),
    )
    t_cont.restore(ckpt_path, mode="continue")
    assert t_cont.cursor == 0 and t_cont.updates == 3 and len(t_cont.lineage) == 1
    res_cont = t_cont.train()
    assert res_cont["updates"] == 5 and res_cont["cursor"] == 2

    # Negative resume guards: tampered recipe, tampered dataset, tampered gate_up_bits must fail closed.
    rejected: dict[str, str] = {}
    for label, bad_corpus, bad_bits, bad_head_rows in (
        ("dataset_mismatch", inputs.alt_corpus, 8, 32),
        ("recipe_mismatch", inputs.corpus, 8, 64),
        ("gate_up_bits_mismatch", inputs.corpus, 4, 32),
    ):
        m_bad = load_dflash2_control(
            inputs.source, inputs.baseline, inputs.target_tables, gate_up_bits=bad_bits
        ).to(device)
        t_bad = DFlash2Trainer(
            m_bad,
            bad_corpus,
            DFlash2TrainConfig(
                output=work / f"bad_{label}",
                updates=6,
                slots=4,
                head_rows=bad_head_rows,
                binary_update=bmode,
                optimization=_fast_opt(plain=False),
                calibration_policy=BinaryCalibration(mode="col_gptq"),
                parent=ckpt_path,
                mode="resume",
            ),
        )
        try:
            t_bad.restore(ckpt_path, mode="resume")
        except ValueError as exc:
            rejected[label] = str(exc)
        else:
            raise AssertionError(f"negative guard {label} did not fail closed")

    return {
        "status": "pass",
        "binary_mode": bmode,
        "fresh_process_resume_byte_exact_gguf": True,
        "gguf_sha256": full_gguf_sha,
        "losses_exact_match": True,
        "continue_mode_updates": res_cont["updates"],
        "negative_guards_rejected": rejected,
    }


def check_suite_5_export_reload_parity(
    device: torch.device, work: Path, *, quantizer: Path | None = None
) -> dict[str, Any]:
    inputs = make_tiny_dflash2_inputs(work / "export_reload", seed=53)
    seqs = _sampled_sequences_from_corpus(inputs.corpus)
    sample = Sample(sequences=len(seqs), windows=4, seed=19)
    cap, windows, _ = inputs.corpus.sample(0)
    anchors = tuple(w.anchor for w in windows[:2])
    report: dict[str, Any] = {}

    for gate_up_bits in (8, 4):
        model = load_dflash2_control(
            inputs.source,
            inputs.baseline,
            inputs.target_tables,
            gate_up_bits=gate_up_bits,
            latent_multiple=None,
        ).to(device)
        calibrate_dflash2(
            model,
            seqs,
            sample=sample,
            slots=4,
            device_search=False,
            policy=BinaryCalibration(mode="col_gptq" if gate_up_bits == 8 else "reference"),
        )
        bound_latents(model, 3.0)
        tcfg = DFlash2TrainConfig(
            output=work / f"er_a{gate_up_bits}",
            updates=3,
            slots=4,
            head_rows=32,
            optimization=_fast_opt(plain=False),
        )
        DFlash2Trainer(model, inputs.corpus, tcfg).train()
        out_gguf = work / f"dflash2_w1a{gate_up_bits}.gguf"
        exp = export_dflash2_w1ax(model, out_gguf)

        reloaded, meta = reload_dflash2_w1ax(out_gguf, inputs.target_tables)
        reloaded = reloaded.to(device)

        # Verify unpacked sign bits are 100% identical for every FFN projection.
        for (n1, p1), (n2, p2) in zip(
            model.named_projections(), reloaded.named_projections(), strict=True
        ):
            assert n1 == n2 and p1.bits == p2.bits
            assert torch.equal(p1.latent_sign >= 0, p2.latent_sign >= 0), f"sign mismatch on {n1}"
            assert torch.equal(p1.scale.clamp_min(0), p2.scale), f"scale mismatch on {n1}"
            assert torch.equal(p1.midpoint, p2.midpoint), f"midpoint mismatch on {n1}"

        with torch.no_grad():
            h1 = model.group_hidden(cap.features, cap.tokens, anchors, slots=4, fused=False)
            h2 = reloaded.group_hidden(cap.features, cap.tokens, anchors, slots=4, fused=False)
            s1 = model.scores(h1)
            s2 = reloaded.scores(h2)
            anc_ids = torch.tensor(
                [cap.tokens[a] for a in anchors], dtype=torch.int64, device=device
            )
            c1, l1, _ = model.selector_lattice(h1, anc_ids)
            c2, l2, _ = reloaded.selector_lattice(h2, anc_ids)
            d1 = greedy_walk_lattice(c1, l1)
            d2 = greedy_walk_lattice(c2, l2)
        hid_err = float((h1 - h2).abs().max())
        logit_err = float((s1 - s2).abs().max())
        sel_err = float((l1 - l2).abs().max())
        # exp(log(x)) can have 1-ULP rounding in FP32 when gain != 1; verify tight bound & exact drafts.
        assert hid_err < 1e-5, f"reload hidden parity mismatch: {hid_err}"
        assert logit_err < 1e-5, f"reload logit parity mismatch: {logit_err}"
        assert sel_err < 1e-5, f"reload selector parity mismatch: {sel_err}"
        assert d1 == d2, f"reload greedy draft mismatch: {d1} != {d2}"
        report[f"w1_a{gate_up_bits}"] = {
            "bytes": exp["bytes"],
            "tensors": exp["tensors"],
            "profile": meta["profile"],
            "private_head": meta["private_head"],
            "tied": meta["tied"],
            "hidden_max_abs_diff": hid_err,
            "logit_max_abs_diff": logit_err,
            "selector_max_abs_diff": sel_err,
            "greedy_draft_exact_match": d1 == d2,
            "sha256": exp["sha256"],
        }

    # Plain 4-bit control export -> reload parity (Q4_K/Q6_K roundtrip).
    m_plain = load_dflash2_control(
        inputs.source, inputs.baseline, inputs.target_tables, plain=True
    ).to(device)
    DFlash2Trainer(
        m_plain,
        inputs.corpus,
        DFlash2TrainConfig(
            output=work / "er_plain", updates=2, slots=4, optimization=_fast_opt(True)
        ),
    ).train()
    plain_gguf = work / "dflash2_plain.gguf"
    exp_plain = export_dflash2_plain(
        m_plain, inputs.baseline, quantizer or inputs.quantizer, plain_gguf
    )
    reloaded_plain, meta_plain = reload_dflash2_plain(plain_gguf, inputs.target_tables)
    reloaded_plain = reloaded_plain.to(device)
    with torch.no_grad():
        hp1 = m_plain.group_hidden(cap.features, cap.tokens, anchors, slots=4, fused=False)
        hp2 = reloaded_plain.group_hidden(cap.features, cap.tokens, anchors, slots=4, fused=False)
        plain_hid_rel = float((hp1 - hp2).norm() / hp1.norm().clamp_min(1e-12))
    assert plain_hid_rel < 0.15, f"plain Q4_K reload relative error too large: {plain_hid_rel}"
    report["plain_4bit"] = {
        "bytes": exp_plain["bytes"],
        "tensors": exp_plain["tensors"],
        "hidden_rel_l2_after_q4k": round(plain_hid_rel, 6),
        "sha256": exp_plain["sha256"],
    }
    return {"status": "pass", "exports": report}


def check_suite_6_full_vocab_cuda(device: torch.device, work: Path) -> dict[str, Any]:
    if device.type != "cuda":
        return {"status": "cpu_skipped_cuda_only"}
    torch.cuda.reset_peak_memory_stats(device)
    cfg = DFlash2Geometry.tiny_synthetic(
        layers=2,
        hidden=256,
        intermediate=256,
        heads=4,
        kv_heads=2,
        head_dim=64,
        slots=8,
        window=32,
        conv_kernel_size=2,
        conv_group_size=64,
        selector_rank=32,
        selector_top_k=8,
    )
    gen = torch.Generator().manual_seed(99)
    tensors = {}
    for name, shape in dflash2_shapes(cfg, GLIMMER_VOCAB_SIZE).items():
        if len(shape) == 1:
            tensors[name] = torch.ones(shape, dtype=torch.float32)
        elif name.endswith(("attn_conv_base", "ffn_conv_base")):
            t = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05
            t[:, 0, :] += 1.0
            tensors[name] = t
        else:
            tensors[name] = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05

    tok_embd = (
        torch.randn((GLIMMER_VOCAB_SIZE, cfg.hidden), generator=gen, dtype=torch.bfloat16) * 0.1
    )
    lm_head = (
        torch.randn((GLIMMER_VOCAB_SIZE, cfg.hidden), generator=gen, dtype=torch.bfloat16) * 0.1
    )
    model = DFlash2Control(
        tensors,
        tok_embd,
        lm_head,
        mask=GLIMMER_MASK_TOKEN_ID,
        geometry=cfg,
        plain=False,
        gate_up_bits=8,
        vocab_dtype=torch.bfloat16,
    ).to(device)
    bound_latents(model, 3.0)

    toks = tuple(((s * 997 + 13) % (GLIMMER_VOCAB_SIZE - 1000)) for s in range(32))
    feats = torch.randn((32, cfg.taps * cfg.hidden), generator=gen, dtype=torch.float16) * 0.2
    windows = tuple(Window(anchor=a, labels=toks[a + 1 : a + 4]) for a in (8, 12, 16, 20, 24))
    cap = Capture(
        record_id="glimmer-202k-synth",
        tokens=toks,
        features=feats,
        windows=windows,
        fused=False,
    )
    corpus = SyntheticCorpus(
        dataset_sha256="synthetic-202k-v1",
        items=((cap, windows, None),),
        fused=False,
        slots=4,
        seed=99,
    )
    tcfg = DFlash2TrainConfig(
        output=work / "cuda_202k",
        updates=3,
        slots=4,
        head_rows=128,
        binary_update="recompute",
        optimization=_fast_opt(plain=False),
    )
    trainer = DFlash2Trainer(model, corpus, tcfg)
    res = trainer.train()
    losses = cast(list[float], res["losses"])
    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0], f"202K vocab loss did not decrease: {losses}"
    # Verify selector lattice & greedy draft also run at full 202,048 vocab!
    with torch.no_grad():
        drafts = model.greedy_draft(feats, toks, (8, 16), slots=4, fused=False)
    assert len(drafts) == 2 and all(
        len(d) == 3 and all(0 <= t < GLIMMER_VOCAB_SIZE for t in d) for d in drafts
    )
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
    counts = cast(dict[str, int], res["binary_counts"])
    assert (
        counts["tf32_calls"] > 0 and counts["packs"] > 0 and counts["recomputed"] == counts["packs"]
    )
    return {
        "status": "pass",
        "vocab_size": GLIMMER_VOCAB_SIZE,
        "mask_token_id": GLIMMER_MASK_TOKEN_ID,
        "vocab_dtype": "bfloat16",
        "losses": [round(x, 5) for x in losses],
        "peak_allocated_mib": round(peak_mib, 1),
        "binary_counts": counts,
        "sample_drafts": drafts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Glimmer DFlash2 trainer/export synthetic verification"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--quantizer", type=Path, help="use a native quantize-table executable for plain exports"
    )
    parser.add_argument("--resume-worker", nargs=2, type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("verification requires enabled assertions")
    torch.set_num_threads(1)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if args.resume_worker:
        _resume_worker(device, *args.resume_worker)
        return
    if args.quantizer is not None:
        args.quantizer = args.quantizer.resolve(strict=True)
    t0 = now()

    with tempfile.TemporaryDirectory(prefix=f"dflash2-smoke-{args.device}-") as tmp:
        work = Path(tmp)
        report: dict[str, Any] = {
            "device": str(device),
            "quantizer": str(args.quantizer or "fixture"),
            "torch_version": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "suites": {},
        }
        suites: tuple[tuple[str, Callable[[torch.device, Path], dict[str, Any]]], ...] = (
            ("suite1_math_parity", check_suite_1_math_parity),
            ("suite2_calibration", check_suite_2_calibration),
            (
                "suite3_qat_and_controls",
                partial(check_suite_3_qat_and_controls, quantizer=args.quantizer),
            ),
            ("suite4_resume_parity", check_suite_4_resume_parity),
            (
                "suite5_export_reload_parity",
                partial(check_suite_5_export_reload_parity, quantizer=args.quantizer),
            ),
            ("suite6_full_vocab_cuda", check_suite_6_full_vocab_cuda),
        )
        for idx, (name, fn) in enumerate(suites, 1):
            st = now()
            res = fn(device, work)
            res["elapsed_s"] = round(now() - st, 3)
            report["suites"][name] = res
            print(f"step={idx} {name}: {res['status']} ({res['elapsed_s']}s)", flush=True)
        report["total_elapsed_s"] = round(now() - t0, 3)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SMOKE_VERIFY_COMPLETE ({args.device}) in {report['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
