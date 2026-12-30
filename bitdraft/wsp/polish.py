import gc
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bitdraft.clock import cuda_sync, now
from bitdraft.io import Record, integer, read_json, record, sequence, string
from bitdraft.model.weights import fusion_identity
from bitdraft.wsp.formats import load_package, save_package, unpack_bits_1, unpack_int_codes
from bitdraft.wsp.quantize import (
    ReleaseDrafter,
    WspCapture,
    apply_package_to_drafter,
    cache_storage,
    expand_capture_paths,
    load_release_bundle,
    load_wsp_capture,
    rms,
    rope,
)


class PolishableMatrix(nn.Module):
    packed: Tensor
    signs: Tensor
    qcodes: Tensor
    packed1: Tensor
    packed2: Tensor
    u1: Tensor
    u2: Tensor
    sp_rows: Tensor
    sp_cols: Tensor

    def __init__(
        self, spec: Record, tensors: Mapping[str, Tensor], prefix: str, device: torch.device
    ) -> None:
        super().__init__()
        self.spec = spec
        self.fmt = string(spec["format"])
        shape = sequence(spec["shape"])
        self.rows, self.cols = integer(shape[0]), integer(shape[1])
        self.gs = integer(spec.get("group_size", self.cols))
        raw_addons = spec.get("addons")
        self.has_sparse = bool(
            raw_addons is not None and record(raw_addons).get("sparse_outliers") is True
        )
        self.bits = 0
        self.scale: nn.Parameter | None = None
        self.mid: nn.Parameter | None = None
        self.zero: nn.Parameter | None = None
        self.scale1: nn.Parameter | None = None
        self.scale2: nn.Parameter | None = None
        self.sp_vals: nn.Parameter | None = None
        if self.fmt == "binary_affine":
            self.register_buffer("packed", tensors[prefix + "packed"].clone())
            self.register_buffer(
                "signs",
                unpack_bits_1(tensors[prefix + "packed"], self.rows, self.cols)
                .to(device)
                .reshape(self.rows, self.cols // self.gs, self.gs),
            )
            self.scale = nn.Parameter(
                tensors[prefix + "scale"].to(device, dtype=torch.float32).clone()
            )
            self.mid = nn.Parameter(tensors[prefix + "mid"].to(device, dtype=torch.float32).clone())
        elif self.fmt == "int_group":
            self.bits = integer(spec["bits"])
            self.register_buffer("packed", tensors[prefix + "packed"].clone())
            self.register_buffer(
                "qcodes",
                unpack_int_codes(tensors[prefix + "packed"], self.rows, self.cols, self.bits)
                .to(device)
                .reshape(self.rows, self.cols // self.gs, self.gs),
            )
            self.scale = nn.Parameter(
                tensors[prefix + "scale"].to(device, dtype=torch.float32).clone()
            )
            self.zero = nn.Parameter(
                tensors[prefix + "zero"].to(device, dtype=torch.float32).clone()
            )
        elif self.fmt == "two_plane":
            self.register_buffer("packed1", tensors[prefix + "packed1"].clone())
            self.register_buffer("packed2", tensors[prefix + "packed2"].clone())
            self.register_buffer(
                "u1",
                unpack_bits_1(tensors[prefix + "packed1"], self.rows, self.cols)
                .to(device)
                .reshape(self.rows, self.cols // self.gs, self.gs),
            )
            self.register_buffer(
                "u2",
                unpack_bits_1(tensors[prefix + "packed2"], self.rows, self.cols)
                .to(device)
                .reshape(self.rows, self.cols // self.gs, self.gs),
            )
            self.scale1 = nn.Parameter(
                tensors[prefix + "scale1"].to(device, dtype=torch.float32).clone()
            )
            self.scale2 = nn.Parameter(
                tensors[prefix + "scale2"].to(device, dtype=torch.float32).clone()
            )
            self.mid = nn.Parameter(tensors[prefix + "mid"].to(device, dtype=torch.float32).clone())
        else:
            raise ValueError(f"unsupported polishable format: {self.fmt}")
        if self.has_sparse:
            self.register_buffer("sp_rows", tensors[prefix + "sparse_rows"].clone())
            self.register_buffer("sp_cols", tensors[prefix + "sparse_cols"].clone())
            self.sp_vals = nn.Parameter(
                tensors[prefix + "sparse_vals"].to(device, dtype=torch.float32).clone()
            )

    def weight(self) -> Tensor:
        if self.fmt == "binary_affine":
            if self.scale is None or self.mid is None:
                raise ValueError("missing binary_affine parameters")
            sc = self.scale.clamp_min(0.0)
            sc_q = sc + (sc.half().float() - sc).detach()
            md_q = self.mid + (self.mid.half().float() - self.mid).detach()
            rec = (self.signs * sc_q[:, :, None] + md_q[:, :, None]).reshape(self.rows, self.cols)
        elif self.fmt == "int_group":
            if self.scale is None or self.zero is None:
                raise ValueError("missing int_group parameters")
            sc = self.scale.clamp_min(1e-7)
            sc_q = sc + (sc.half().float() - sc).detach()
            zr_q = self.zero + (self.zero.half().float() - self.zero).detach()
            rec = (self.qcodes * sc_q[:, :, None] + zr_q[:, :, None]).reshape(self.rows, self.cols)
        elif self.fmt == "two_plane":
            if self.scale1 is None or self.scale2 is None or self.mid is None:
                raise ValueError("missing two_plane parameters")
            s1, s2 = self.scale1.clamp_min(0.0), self.scale2.clamp_min(0.0)
            s1_q = s1 + (s1.half().float() - s1).detach()
            s2_q = s2 + (s2.half().float() - s2).detach()
            md_q = self.mid + (self.mid.half().float() - self.mid).detach()
            rec = (
                self.u1 * s1_q[:, :, None] + self.u2 * s2_q[:, :, None] + md_q[:, :, None]
            ).reshape(self.rows, self.cols)
        else:
            raise ValueError(f"unsupported polishable format: {self.fmt}")
        if self.has_sparse and self.sp_vals is not None and self.sp_rows.numel() > 0:
            sv_q = self.sp_vals + (self.sp_vals.half().float() - self.sp_vals).detach()
            delta = torch.zeros_like(rec)
            delta.index_put_(
                (self.sp_rows.long().to(rec.device), self.sp_cols.long().to(rec.device)),
                sv_q,
                accumulate=False,
            )
            rec = rec + delta
        return rec

    def export_tensors(self, prefix: str) -> dict[str, Tensor]:
        for pname, param in self.named_parameters():
            if not bool(torch.isfinite(param.detach()).all()):
                raise ValueError(f"nonfinite polish parameter: {prefix}{pname}")
        out: dict[str, Tensor] = {}
        if self.fmt == "binary_affine":
            if self.scale is None or self.mid is None:
                raise ValueError("missing binary_affine parameters")
            out[prefix + "packed"] = self.packed.cpu()
            out[prefix + "scale"] = self.scale.detach().clamp_min(0.0).half().cpu()
            out[prefix + "mid"] = self.mid.detach().half().cpu()
        elif self.fmt == "int_group":
            if self.scale is None or self.zero is None:
                raise ValueError("missing int_group parameters")
            out[prefix + "packed"] = self.packed.cpu()
            out[prefix + "scale"] = self.scale.detach().clamp_min(1e-7).half().cpu()
            out[prefix + "zero"] = self.zero.detach().half().cpu()
        elif self.fmt == "two_plane":
            if self.scale1 is None or self.scale2 is None or self.mid is None:
                raise ValueError("missing two_plane parameters")
            out[prefix + "packed1"] = self.packed1.cpu()
            out[prefix + "packed2"] = self.packed2.cpu()
            out[prefix + "scale1"] = self.scale1.detach().clamp_min(0.0).half().cpu()
            out[prefix + "scale2"] = self.scale2.detach().clamp_min(0.0).half().cpu()
            out[prefix + "mid"] = self.mid.detach().half().cpu()
        if self.has_sparse and self.sp_vals is not None:
            out[prefix + "sparse_rows"] = self.sp_rows.cpu()
            out[prefix + "sparse_cols"] = self.sp_cols.cpu()
            out[prefix + "sparse_vals"] = self.sp_vals.detach().half().cpu()
        for name, tensor in out.items():
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"nonfinite exported polish tensor: {name}")
        return out


def forward_drafter_diff(
    drafter: ReleaseDrafter,
    mods: Mapping[str, PolishableMatrix],
    norm_params: Mapping[str, nn.Parameter],
    features: Tensor,
    tokens: Sequence[int],
    anchors: Sequence[int],
    fused: bool,
    slots: int = 4,
) -> Tensor:
    cfg, device = drafter.cfg, drafter.device
    anchor_list: list[int] = [int(a) for a in anchors]
    max_ctx = max(anchor_list)
    vals = features[:max_ctx].to(device, dtype=torch.float32)
    if not fused:
        w_fc = mods["fc.weight"].weight() if "fc.weight" in mods else drafter.fc_weight
        vals = F.linear(vals, w_fc)
    encoded = rms(vals, norm_params.get("enc.output_norm.weight", drafter.enc_norm), cfg.epsilon)
    pos_ctx = torch.arange(max_ctx, device=device)
    contexts: list[tuple[Tensor, Tensor]] = []
    for i, al in enumerate(drafter.attn_layers):
        wk = (
            mods[f"blk.{i}.attn_k.weight"].weight()
            if f"blk.{i}.attn_k.weight" in mods
            else al.k_weight
        )
        wv = (
            mods[f"blk.{i}.attn_v.weight"].weight()
            if f"blk.{i}.attn_v.weight" in mods
            else al.v_weight
        )
        k_norm = norm_params.get(f"blk.{i}.attn_k_norm.weight", al.k_norm)
        k = rope(
            rms(F.linear(encoded, wk).view(-1, cfg.kv_heads, cfg.head_dim), k_norm, cfg.epsilon),
            pos_ctx,
            cfg.theta,
        )
        v = F.linear(encoded, wv).view(-1, cfg.kv_heads, cfg.head_dim)
        contexts.append((cache_storage(k), cache_storage(v)))
    count = len(anchor_list)
    starts = torch.tensor(anchor_list, device=device)
    offsets = torch.arange(slots, device=device)
    positions = starts[:, None] + offsets[None, :]
    context_positions = torch.arange(max_ctx, device=device)
    state = drafter.mask_row[None, None, :].expand(count, slots, cfg.hidden).clone()
    state[:, 0, :] = drafter.embed_tokens([tokens[a] for a in anchor_list])
    state = state.reshape(count * slots, cfg.hidden)
    visible = context_positions[None, None, :] < starts[:, None, None]
    local = visible & (
        (positions[:, :, None] - context_positions[None, None, :]).abs() < cfg.window
    )
    slot_local = (offsets[:, None] - offsets[None, :]).abs() < cfg.window
    groups, heads = cfg.heads // cfg.kv_heads, cfg.kv_heads
    flat, scale = positions.reshape(-1), math.sqrt(cfg.head_dim)
    for i, (al, fl) in enumerate(zip(drafter.attn_layers, drafter.ffn_layers, strict=True)):
        final = i == cfg.layers - 1
        ctx_k, ctx_v = contexts[i]
        norm = rms(state, norm_params.get(f"blk.{i}.attn_norm.weight", al.attn_norm), cfg.epsilon)
        wq = (
            mods[f"blk.{i}.attn_q.weight"].weight()
            if f"blk.{i}.attn_q.weight" in mods
            else al.q_weight
        )
        wk = (
            mods[f"blk.{i}.attn_k.weight"].weight()
            if f"blk.{i}.attn_k.weight" in mods
            else al.k_weight
        )
        wv = (
            mods[f"blk.{i}.attn_v.weight"].weight()
            if f"blk.{i}.attn_v.weight" in mods
            else al.v_weight
        )
        wo = (
            mods[f"blk.{i}.attn_output.weight"].weight()
            if f"blk.{i}.attn_output.weight" in mods
            else al.o_weight
        )
        q_norm = norm_params.get(f"blk.{i}.attn_q_norm.weight", al.q_norm)
        k_norm = norm_params.get(f"blk.{i}.attn_k_norm.weight", al.k_norm)
        q = rope(
            rms(F.linear(norm, wq).view(-1, cfg.heads, cfg.head_dim), q_norm, cfg.epsilon),
            flat,
            cfg.theta,
        )
        k = cache_storage(
            rope(
                rms(F.linear(norm, wk).view(-1, heads, cfg.head_dim), k_norm, cfg.epsilon),
                flat,
                cfg.theta,
            )
        )
        v = cache_storage(F.linear(norm, wv).view(-1, heads, cfg.head_dim))
        q_g = (
            q.view(count, slots, heads, groups, cfg.head_dim)
            .permute(2, 0, 3, 1, 4)
            .reshape(heads, count, groups * slots, cfg.head_dim)
        )
        ctx_scores = (
            torch.matmul(
                q_g.view(heads, count * groups * slots, cfg.head_dim), ctx_k.permute(1, 2, 0)
            ).view(heads, count, groups, slots, max_ctx)
            / scale
        ).masked_fill(~(visible if final else local)[None, :, None], -torch.inf)
        slot_scores = (
            torch.matmul(q_g, k.view(count, slots, heads, cfg.head_dim).permute(2, 0, 3, 1)).view(
                heads, count, groups, slots, slots
            )
            / scale
        )
        if not final:
            slot_scores = slot_scores.masked_fill(~slot_local, -torch.inf)
        weights = F.softmax(torch.cat((ctx_scores, slot_scores), -1), -1)
        ctx_w, slot_w = weights.split_with_sizes([max_ctx, slots], -1)
        attended = torch.matmul(
            ctx_w.view(heads, count * groups * slots, max_ctx), ctx_v.permute(1, 0, 2)
        ).view(heads, count, groups, slots, cfg.head_dim) + torch.matmul(
            slot_w.view(heads, count, groups * slots, slots),
            v.view(count, slots, heads, cfg.head_dim).permute(2, 0, 1, 3),
        ).view(heads, count, groups, slots, cfg.head_dim)
        residual = state + F.linear(attended.permute(1, 3, 0, 2, 4).reshape(count * slots, -1), wo)
        ffn_norm = norm_params.get(f"blk.{i}.ffn_norm.weight", al.ffn_norm)
        state = residual + drafter.ffn(rms(residual, ffn_norm, cfg.epsilon), fl)
    out_n = norm_params.get("output_norm.weight", drafter.out_norm)
    return rms(state, out_n, cfg.epsilon).view(count, slots, cfg.hidden)[:, 1:, :]


def _shortlist_ce_loss(
    drafter: ReleaseDrafter,
    cand_h: Tensor,
    capture: WspCapture,
    batch_anchors: Sequence[int],
    active_map: Mapping[int, int],
    scoring_rows: Tensor,
) -> Tensor:
    pred_vecs: list[Tensor] = []
    targets: list[int] = []
    n_pred = cand_h.shape[1]
    for a_idx, anchor in enumerate(batch_anchors):
        labels = capture.labels_by_anchor.get(anchor, ())
        for s in range(min(n_pred, len(labels))):
            local_id = active_map.get(labels[s])
            if local_id is not None:
                pred_vecs.append(cand_h[a_idx, s])
                targets.append(local_id)
    if not pred_vecs:
        return cand_h.sum() * 0.0
    logits = F.linear(torch.stack(pred_vecs, dim=0), scoring_rows)
    return F.cross_entropy(logits, torch.tensor(targets, dtype=torch.long, device=drafter.device))


def polish_package(
    init_pkg: Path,
    out_pkg: Path,
    drafter_gguf: Path,
    captures: Sequence[Path],
    steps: int = 80,
    lr: float = 3e-5,
    grad_accum: int = 4,
    seed: int = 2026,
    device: str = "cuda",
    target_gguf: Path | None = None,
    objective: Literal["mse", "ce", "mse+ce"] = "mse",
    ce_weight: float = 0.1,
    slots: int = 4,
    anchors_per_step: int = 8,
    out_name: str | None = None,
) -> Record:
    if steps < 1 or grad_accum < 1 or anchors_per_step < 1 or slots < 2:
        raise ValueError("invalid polish hyperparameters")
    if objective not in ("mse", "ce", "mse+ce"):
        raise ValueError(f"unsupported polish objective: {objective}")
    dev = torch.device(device)
    t0 = now()
    bundle = load_release_bundle(drafter_gguf, target_gguf)
    manifest, tensors = load_package(init_pkg)
    drafter, _ = apply_package_to_drafter(init_pkg, bundle, dev, simulate_q8_1=False)
    ref_drafter = ReleaseDrafter(bundle, dev, simulate_q8_1=False)
    mods_by_name: dict[str, PolishableMatrix] = {}
    for mname, raw_spec in record(manifest.get("matrices", {})).items():
        if mname == "fc.weight":
            continue
        mspec = record(raw_spec)
        if string(mspec["format"]) in ("binary_affine", "int_group", "two_plane"):
            mods_by_name[mname] = PolishableMatrix(mspec, tensors, f"{mname}__", dev)
    norms_by_name: dict[str, nn.Parameter] = {
        nname: nn.Parameter(tensors[string(raw_tkey)].to(dev, dtype=torch.float32).clone())
        for nname, raw_tkey in record(manifest.get("norms", {})).items()
    }
    params: list[nn.Parameter] = [
        p for mod in mods_by_name.values() for p in mod.parameters()
    ] + list(norms_by_name.values())
    if not params:
        raise ValueError("no polishable parameters found in package")
    init_snap = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    rng = torch.Generator().manual_seed(seed)
    expected_fusion_sha: str | None = None
    loaded_caps: list[WspCapture] = []
    for cap_path in expand_capture_paths(captures):
        cap = load_wsp_capture(cap_path, hidden=bundle.geometry.hidden)
        if cap.fused:
            meta_path = (
                cap_path / "fused-metadata.json"
                if cap_path.is_dir() and (cap_path / "fused-metadata.json").is_file()
                else cap_path / "training-metadata.json"
                if cap_path.is_dir()
                else cap_path
            )
            cap_fusion_sha = string(read_json(meta_path)["fusion_sha256"])
            if expected_fusion_sha is None:
                expected_fusion_sha = fusion_identity(bundle.fc_weight)
            if cap_fusion_sha != expected_fusion_sha:
                raise ValueError("fused capture fusion_sha256 does not match drafter fc.weight")
        if len(cap.anchors) >= anchors_per_step:
            loaded_caps.append(cap)
    if not loaded_caps:
        raise ValueError("no eligible calibration captures for WSP polish")
    if drafter.active_shortlist_indices is not None:
        scoring_rows = drafter.scoring_rows[drafter.active_shortlist_indices].detach()
        idx_cpu = drafter.active_shortlist_indices.cpu()
        active_map = {
            drafter.shortlist_ids[int(idx_cpu[i].item())]: i for i in range(idx_cpu.numel())
        }
    else:
        scoring_rows = drafter.scoring_rows.detach()
        active_map = drafter.shortlist_map
    losses: list[float] = []
    micro_idx = 0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            cap = loaded_caps[micro_idx % len(loaded_caps)]
            micro_idx += 1
            perm = torch.randperm(len(cap.anchors), generator=rng)[:anchors_per_step]
            batch_a = sorted(cap.anchors[int(perm[j].item())] for j in range(perm.numel()))
            needed = set(cap.tokens[: max(batch_a) + 1])
            drafter.prefetch_missing_rows(needed)
            ref_drafter.prefetch_missing_rows(needed)
            cand_h = forward_drafter_diff(
                drafter,
                mods_by_name,
                norms_by_name,
                cap.features,
                cap.tokens,
                batch_a,
                fused=cap.fused,
                slots=slots,
            )
            if objective == "ce":
                loss = (
                    _shortlist_ce_loss(drafter, cand_h, cap, batch_a, active_map, scoring_rows)
                    / grad_accum
                )
            else:
                with torch.no_grad():
                    ref_enc = ref_drafter.encode(cap.features, max(batch_a), fused=cap.fused)
                    ref_ctx = ref_drafter.compute_contexts(ref_enc)
                    ref_h = (
                        ref_drafter.group_hidden(ref_ctx, cap.tokens, batch_a, slots=slots)[
                            :, 1:, :
                        ]
                        .detach()
                        .clone()
                    )
                mse = F.mse_loss(cand_h, ref_h)
                if objective == "mse+ce":
                    ce = _shortlist_ce_loss(drafter, cand_h, cap, batch_a, active_map, scoring_rows)
                    loss = (mse + ce_weight * ce) / grad_accum
                else:
                    loss = mse / grad_accum
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite polish loss")
            torch.autograd.backward(loss)
            step_loss += float(loss.item())
        if not math.isfinite(step_loss):
            raise ValueError("nonfinite polish loss")
        for param in params:
            if param.grad is not None and not bool(torch.isfinite(param.grad).all()):
                raise ValueError("nonfinite polish gradient")
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 0.5)
        if not bool(torch.isfinite(grad_norm)):
            raise ValueError("nonfinite polish gradient")
        opt.step()
        for param in params:
            if not bool(torch.isfinite(param.detach()).all()):
                raise ValueError("nonfinite polish parameter")
        sched.step()
        losses.append(step_loss)
    for param in params:
        if not bool(torch.isfinite(param.detach()).all()):
            raise ValueError("nonfinite polish parameter")
    max_param_delta = max(
        float((p.detach() - p0).abs().max().item()) for p, p0 in zip(params, init_snap, strict=True)
    )
    if not math.isfinite(max_param_delta) or max_param_delta <= 1e-6:
        raise ValueError("WSP polish produced zero parameter change")
    new_tensors = dict(tensors)
    for mname, mod in mods_by_name.items():
        new_tensors.update(mod.export_tensors(f"{mname}__"))
    for nname, raw_tkey in record(manifest.get("norms", {})).items():
        norm_tensor = norms_by_name[nname].detach().cpu()
        if not bool(torch.isfinite(norm_tensor).all()):
            raise ValueError(f"nonfinite exported polish norm: {nname}")
        new_tensors[string(raw_tkey)] = norm_tensor
    final_name = out_name if out_name is not None else out_pkg.name
    loss_start = round(sum(losses[:8]) / min(8, len(losses)), 5)
    loss_end = round(sum(losses[-8:]) / min(8, len(losses)), 5)
    n_records = len(loaded_caps)
    records_used = min(micro_idx, n_records)
    new_manifest: Record = dict(manifest)
    new_manifest["name"] = final_name
    new_manifest["qat_polish"] = {
        "init_package": str(init_pkg),
        "objective": objective,
        "steps": steps,
        "lr": lr,
        "grad_accum": grad_accum,
        "seed": seed,
        "records": n_records,
        "microbatches": micro_idx,
        "records_used": records_used,
        "loss_start": loss_start,
        "loss_end": loss_end,
        "max_param_delta": round(max_param_delta, 6),
    }
    save_package(out_pkg, new_manifest, new_tensors)
    if dev.type == "cuda":
        cuda_sync()
    elapsed = round(now() - t0, 2)
    del drafter, ref_drafter, loaded_caps
    gc.collect()
    return {
        "name": final_name,
        "out_pkg": str(out_pkg),
        "objective": objective,
        "elapsed_s": elapsed,
        "loss_start": loss_start,
        "loss_end": loss_end,
        "max_param_delta": round(max_param_delta, 6),
        "records_used": records_used,
        "microbatches": micro_idx,
    }
