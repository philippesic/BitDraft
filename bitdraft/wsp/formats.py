import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

import torch
from torch import Tensor

from bitdraft.io import (
    Record,
    integer,
    read_json,
    record,
    sequence,
    sha256_bytes,
    string,
    write_json,
)

WSP_PACKAGE_SCHEMA = "wsp-package-v1"
SUPPORTED_MATRIX_FORMATS = frozenset(
    {
        "unchanged",
        "binary_affine",
        "two_plane",
        "int_group",
        "head_mixed",
        "col_mixed",
    }
)


class _BytesView(Protocol):
    def tobytes(self) -> bytes: ...


def tensor_sha256(tensor: Tensor) -> str:
    raw = cast(_BytesView, tensor.detach().cpu().contiguous().numpy())
    return sha256_bytes(raw.tobytes())


def _shape_pair(spec: Record) -> tuple[int, int]:
    raw = sequence(spec["shape"])
    if len(raw) != 2:
        raise ValueError("matrix shape must have two dimensions")
    return integer(raw[0]), integer(raw[1])


def pack_bits_1(signs: Tensor) -> Tensor:
    if signs.ndim != 2 or signs.shape[1] % 8 != 0:
        raise ValueError("pack_bits_1 requires 2D tensor with width divisible by 8")
    rows, cols = signs.shape
    bits = (signs.detach().cpu().to(torch.float32) >= 0).to(torch.uint8)
    shifts = torch.arange(8, dtype=torch.uint8)
    packed = (bits.reshape(rows, cols // 8, 8) << shifts).sum(dim=-1, dtype=torch.uint8)
    return packed.contiguous()


def unpack_bits_1(packed: Tensor, rows: int, cols: int) -> Tensor:
    shifts = torch.arange(8, dtype=torch.uint8)
    bits = ((packed.detach().cpu().to(torch.uint8).unsqueeze(-1) >> shifts) & 1).reshape(rows, -1)
    if bits.shape[1] < cols:
        raise ValueError("packed 1-bit tensor narrower than target columns")
    return torch.where(bits[:, :cols] != 0, 1.0, -1.0)


def pack_int_codes(codes: Tensor, bits: int) -> Tensor:
    if codes.ndim != 2:
        raise ValueError("pack_int_codes requires 2D codes tensor")
    rows, cols = codes.shape
    cpu = codes.detach().cpu()
    if bits == 2:
        if cols % 4 != 0:
            raise ValueError("2-bit packing requires width divisible by 4")
        g = cpu.to(torch.uint8).reshape(rows, cols // 4, 4)
        return (g[:, :, 0] | (g[:, :, 1] << 2) | (g[:, :, 2] << 4) | (g[:, :, 3] << 6)).contiguous()
    if bits == 4:
        if cols % 2 != 0:
            raise ValueError("4-bit packing requires even width")
        g = cpu.to(torch.uint8).reshape(rows, cols // 2, 2)
        return (g[:, :, 0] | (g[:, :, 1] << 4)).contiguous()
    if bits == 3:
        if cols % 8 != 0:
            raise ValueError("3-bit packing requires width divisible by 8")
        g32 = cpu.to(torch.int32).reshape(rows, cols // 8, 8)
        shifts = torch.arange(0, 24, 3, dtype=torch.int32)
        p24 = (g32 << shifts).sum(dim=-1)
        bshifts = torch.arange(0, 24, 8, dtype=torch.int32)
        return ((p24.unsqueeze(-1) >> bshifts) & 255).to(torch.uint8).reshape(rows, cols // 8 * 3)
    raise ValueError(f"unsupported bit width: {bits}")


def unpack_int_codes(packed: Tensor, rows: int, cols: int, bits: int) -> Tensor:
    cpu = packed.detach().cpu().to(torch.uint8)
    if bits == 2:
        shifts = torch.arange(0, 8, 2, dtype=torch.uint8)
        return ((cpu.unsqueeze(-1) >> shifts) & 3).reshape(rows, cols).to(torch.float32)
    if bits == 4:
        shifts = torch.arange(0, 8, 4, dtype=torch.uint8)
        return ((cpu.unsqueeze(-1) >> shifts) & 15).reshape(rows, cols).to(torch.float32)
    if bits == 3:
        b = cpu.to(torch.int32).reshape(rows, cols // 8, 3)
        bshifts = torch.arange(0, 24, 8, dtype=torch.int32)
        v = (b << bshifts).sum(dim=-1)
        shifts = torch.arange(0, 24, 3, dtype=torch.int32)
        return ((v.unsqueeze(-1) >> shifts) & 7).reshape(rows, cols).to(torch.float32)
    raise ValueError(f"unsupported bit width: {bits}")


def encode_binary_affine(
    weight: Tensor,
    group_size: int = 128,
    n_iters: int = 0,
    act_diag: Tensor | None = None,
) -> tuple[Record, dict[str, Tensor]]:
    rows, cols = weight.shape
    wf = weight.detach().float()
    gs = cols if group_size <= 0 else group_size
    if cols % gs != 0:
        raise ValueError("weight width must be divisible by group_size")
    g = wf.reshape(rows, cols // gs, gs)
    imp = (
        act_diag.detach().float().clamp_min(1e-8).reshape(1, cols // gs, gs)
        if act_diag is not None
        else torch.ones((1, cols // gs, gs), dtype=torch.float32, device=wf.device)
    )
    imp_sum = imp.sum(-1, keepdim=True)
    mid = (g * imp).sum(-1, keepdim=True) / imp_sum
    centered = g - mid
    signs = torch.where(centered >= 0, 1.0, -1.0)
    scale = (centered.abs() * imp).sum(-1, keepdim=True) / imp_sum
    for _ in range(n_iters):
        s_imp = (signs * imp).sum(-1, keepdim=True)
        w_imp = (g * imp).sum(-1, keepdim=True)
        ws_imp = (g * signs * imp).sum(-1, keepdim=True)
        det = imp_sum * imp_sum - s_imp.square()
        safe = torch.where(det > 1e-12, det, torch.ones_like(det))
        new_scale = torch.where(
            det > 1e-12, (imp_sum * ws_imp - s_imp * w_imp) / safe, scale
        ).clamp_min(0.0)
        new_mid = torch.where(det > 1e-12, (imp_sum * w_imp - s_imp * ws_imp) / safe, mid)
        signs = torch.where(g >= new_mid, 1.0, -1.0)
        scale, mid = new_scale, new_mid
    spec: Record = {"format": "binary_affine", "shape": [rows, cols], "group_size": gs}
    tensors = {
        "packed": pack_bits_1(signs.reshape(rows, cols)),
        "scale": scale.squeeze(-1).half().cpu(),
        "mid": mid.squeeze(-1).half().cpu(),
    }
    return spec, tensors


def decode_binary_affine(
    spec: Record, tensors: Mapping[str, Tensor], device: torch.device
) -> tuple[Tensor, int]:
    rows, cols = _shape_pair(spec)
    gs = integer(spec["group_size"])
    if cols % gs != 0:
        raise ValueError("binary_affine width not divisible by group_size")
    packed, scale, mid = tensors["packed"], tensors["scale"], tensors["mid"]
    if (
        packed.dtype != torch.uint8
        or tuple(packed.shape) != (rows, cols // 8)
        or scale.dtype != torch.float16
        or tuple(scale.shape) != (rows, cols // gs)
        or mid.dtype != torch.float16
        or tuple(mid.shape) != (rows, cols // gs)
        or not bool(torch.isfinite(scale).all())
        or not bool(torch.isfinite(mid).all())
    ):
        raise ValueError("invalid binary_affine tensor operands")
    signs = unpack_bits_1(packed, rows, cols).to(device).reshape(rows, cols // gs, gs)
    rec = (
        signs * scale.to(device, dtype=torch.float32)[:, :, None]
        + mid.to(device, dtype=torch.float32)[:, :, None]
    )
    nbytes = packed.numel() * packed.element_size() + (scale.numel() + mid.numel()) * 2
    return rec.reshape(rows, cols), int(nbytes)


def encode_two_plane(
    weight: Tensor, group_size: int = 128, act_diag: Tensor | None = None
) -> tuple[Record, dict[str, Tensor]]:
    rows, cols = weight.shape
    wf = weight.detach().float()
    gs = cols if group_size <= 0 else group_size
    if cols % gs != 0:
        raise ValueError("two_plane width not divisible by group_size")
    g = wf.reshape(rows, cols // gs, gs)
    imp = (
        act_diag.detach().float().clamp_min(1e-8).reshape(1, cols // gs, gs)
        if act_diag is not None
        else torch.ones((1, cols // gs, gs), dtype=torch.float32, device=wf.device)
    )
    imp_sum = imp.sum(-1, keepdim=True)
    mid = (g * imp).sum(-1, keepdim=True) / imp_sum
    r1 = g - mid
    s1 = torch.where(r1 >= 0, 1.0, -1.0)
    a1 = ((r1 * s1 * imp).sum(-1, keepdim=True) / imp_sum).clamp_min(0.0)
    r2 = r1 - a1 * s1
    s2 = torch.where(r2 >= 0, 1.0, -1.0)
    a2 = ((r2 * s2 * imp).sum(-1, keepdim=True) / imp_sum).clamp_min(0.0)
    for _ in range(3):
        r1_ref = g - mid - a2 * s2
        s1 = torch.where(r1_ref >= 0, 1.0, -1.0)
        a1 = ((r1_ref * s1 * imp).sum(-1, keepdim=True) / imp_sum).clamp_min(0.0)
        r2_ref = g - mid - a1 * s1
        s2 = torch.where(r2_ref >= 0, 1.0, -1.0)
        a2 = ((r2_ref * s2 * imp).sum(-1, keepdim=True) / imp_sum).clamp_min(0.0)
        mid = ((g - a1 * s1 - a2 * s2) * imp).sum(-1, keepdim=True) / imp_sum
    spec: Record = {"format": "two_plane", "shape": [rows, cols], "group_size": gs}
    tensors = {
        "packed1": pack_bits_1(s1.reshape(rows, cols)),
        "packed2": pack_bits_1(s2.reshape(rows, cols)),
        "scale1": a1.squeeze(-1).half().cpu(),
        "scale2": a2.squeeze(-1).half().cpu(),
        "mid": mid.squeeze(-1).half().cpu(),
    }
    return spec, tensors


def decode_two_plane(
    spec: Record, tensors: Mapping[str, Tensor], device: torch.device
) -> tuple[Tensor, int]:
    rows, cols = _shape_pair(spec)
    gs = integer(spec["group_size"])
    p1, p2 = tensors["packed1"], tensors["packed2"]
    s1, s2, mid = tensors["scale1"], tensors["scale2"], tensors["mid"]
    gshape = (rows, cols // gs)
    if (
        p1.dtype != torch.uint8
        or p2.dtype != torch.uint8
        or tuple(p1.shape) != (rows, cols // 8)
        or tuple(p2.shape) != (rows, cols // 8)
        or tuple(s1.shape) != gshape
        or tuple(s2.shape) != gshape
        or tuple(mid.shape) != gshape
        or not bool(torch.isfinite(s1).all())
        or not bool(torch.isfinite(s2).all())
        or not bool(torch.isfinite(mid).all())
    ):
        raise ValueError("invalid two_plane tensor operands")
    u1 = unpack_bits_1(p1, rows, cols).to(device).reshape(rows, cols // gs, gs)
    u2 = unpack_bits_1(p2, rows, cols).to(device).reshape(rows, cols // gs, gs)
    rec = (
        u1 * s1.to(device, dtype=torch.float32)[:, :, None]
        + u2 * s2.to(device, dtype=torch.float32)[:, :, None]
        + mid.to(device, dtype=torch.float32)[:, :, None]
    )
    nbytes = p1.numel() + p2.numel() + (s1.numel() + s2.numel() + mid.numel()) * 2
    return rec.reshape(rows, cols), int(nbytes)


def encode_int_group(
    weight: Tensor,
    bits: int = 2,
    group_size: int = 128,
    clip_grid: bool = True,
    act_diag: Tensor | None = None,
) -> tuple[Record, dict[str, Tensor]]:
    rows, cols = weight.shape
    wf = weight.detach().float()
    if bits not in (2, 3, 4) or cols % group_size != 0:
        raise ValueError("int_group requires bits in {2,3,4} and width divisible by group_size")
    g = wf.reshape(rows, cols // group_size, group_size)
    imp = (
        act_diag.detach().float().clamp_min(1e-8).reshape(1, cols // group_size, group_size)
        if act_diag is not None
        else torch.ones((1, cols // group_size, group_size), dtype=torch.float32, device=wf.device)
    )
    qmax = (1 << bits) - 1
    lo_raw = g.amin(-1, keepdim=True)
    hi_raw = g.amax(-1, keepdim=True)
    if clip_grid:
        best_err = torch.full(lo_raw.shape, torch.inf, device=wf.device)
        best_lo = lo_raw.clone()
        best_scale = ((hi_raw - lo_raw) / qmax).clamp_min(1e-12)
        mid_g = 0.5 * (lo_raw + hi_raw)
        half_span = 0.5 * (hi_raw - lo_raw)
        for shrink in (1.0, 0.92, 0.84, 0.76, 0.68):
            lo = mid_g - shrink * half_span
            hi = mid_g + shrink * half_span
            sc = ((hi - lo) / qmax).clamp_min(1e-12)
            q = ((g - lo) / sc).round().clamp(0, qmax)
            err = (imp * (q * sc + lo - g).square()).sum(-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_lo = torch.where(better, lo, best_lo)
            best_scale = torch.where(better, sc, best_scale)
        lo, sc = best_lo, best_scale
    else:
        lo, sc = lo_raw, ((hi_raw - lo_raw) / qmax).clamp_min(1e-12)
    sc_h = sc.half().float().clamp_min(1e-8)
    lo_h = lo.half().float()
    codes = ((g - lo_h) / sc_h).round().clamp(0, qmax).to(torch.uint8).reshape(rows, cols)
    spec: Record = {
        "format": "int_group",
        "shape": [rows, cols],
        "bits": bits,
        "group_size": group_size,
    }
    tensors = {
        "packed": pack_int_codes(codes, bits),
        "scale": sc_h.squeeze(-1).half().cpu(),
        "zero": lo_h.squeeze(-1).half().cpu(),
    }
    return spec, tensors


def decode_int_group(
    spec: Record, tensors: Mapping[str, Tensor], device: torch.device
) -> tuple[Tensor, int]:
    rows, cols = _shape_pair(spec)
    bits = integer(spec["bits"])
    gs = integer(spec["group_size"])
    packed, scale, zero = tensors["packed"], tensors["scale"], tensors["zero"]
    if (
        packed.dtype != torch.uint8
        or tuple(packed.shape) != (rows, cols * bits // 8)
        or tuple(scale.shape) != (rows, cols // gs)
        or tuple(zero.shape) != (rows, cols // gs)
        or not bool(torch.isfinite(scale).all())
        or not bool(torch.isfinite(zero).all())
    ):
        raise ValueError("invalid int_group tensor operands")
    q = unpack_int_codes(packed, rows, cols, bits).to(device).reshape(rows, cols // gs, gs)
    rec = (
        q * scale.to(device, dtype=torch.float32)[:, :, None]
        + zero.to(device, dtype=torch.float32)[:, :, None]
    )
    nbytes = packed.numel() + (scale.numel() + zero.numel()) * 2
    return rec.reshape(rows, cols), int(nbytes)


def encode_sparse_residuals(delta: Tensor, cols: Sequence[int]) -> dict[str, Tensor]:
    col_list: list[int] = [int(c) for c in cols]
    if delta.ndim != 2 or delta.shape[1] != len(col_list):
        raise ValueError("sparse residual shape does not match column list")
    rows = delta.shape[0]
    r_grid = torch.arange(rows, dtype=torch.int32)[:, None].expand(rows, len(col_list)).reshape(-1)
    c_grid = torch.tensor(col_list, dtype=torch.int16)[None, :].expand(rows, len(col_list))
    return {
        "sparse_rows": r_grid.contiguous(),
        "sparse_cols": c_grid.reshape(-1).contiguous(),
        "sparse_vals": delta.detach().half().reshape(-1).cpu().contiguous(),
    }


def apply_sparse_residuals(
    rec: Tensor, tensors: Mapping[str, Tensor], prefix: str, device: torch.device
) -> tuple[Tensor, int]:
    rows, cols = rec.shape
    r_idx = tensors[prefix + "sparse_rows"]
    c_idx = tensors[prefix + "sparse_cols"]
    vals = tensors[prefix + "sparse_vals"]
    if (
        r_idx.dtype != torch.int32
        or c_idx.dtype != torch.int16
        or vals.dtype != torch.float16
        or r_idx.ndim != 1
        or r_idx.shape != c_idx.shape
        or r_idx.shape != vals.shape
        or not bool(torch.isfinite(vals).all())
    ):
        raise ValueError("invalid sparse residual tensors")
    if r_idx.numel() > 0:
        r_l, c_l = r_idx.long(), c_idx.long()
        if (
            int(r_l.min().item()) < 0
            or int(r_l.max().item()) >= rows
            or int(c_l.min().item()) < 0
            or int(c_l.max().item()) >= cols
        ):
            raise ValueError("sparse residual index out of range")
        lin = r_l * cols + c_l
        uniq = cast(Tensor, torch.unique(lin))
        if int(uniq.numel()) != int(lin.numel()):
            raise ValueError("duplicate sparse residual coordinates")
        rec = rec.clone()
        rec[r_l.to(device), c_l.to(device)] += vals.to(device, dtype=torch.float32)
    row_idx_bytes = 2 if rows <= 65535 else 4
    return rec, int(r_idx.numel()) * (row_idx_bytes + 4)


def decode_matrix(
    spec: Record,
    tensors: Mapping[str, Tensor],
    prefix: str,
    ref_weight: Tensor,
    ref_bytes: int,
    device: torch.device,
) -> tuple[Tensor, int]:
    fmt = string(spec["format"])
    if fmt not in SUPPORTED_MATRIX_FORMATS:
        raise ValueError(f"unsupported WSP matrix format: {fmt}")
    if fmt == "unchanged":
        return ref_weight.to(device), int(ref_bytes)
    if fmt == "binary_affine":
        sub = {k: tensors[prefix + k] for k in ("packed", "scale", "mid")}
        rec, nb = decode_binary_affine(spec, sub, device)
    elif fmt == "two_plane":
        sub = {k: tensors[prefix + k] for k in ("packed1", "packed2", "scale1", "scale2", "mid")}
        rec, nb = decode_two_plane(spec, sub, device)
    elif fmt == "int_group":
        sub = {k: tensors[prefix + k] for k in ("packed", "scale", "zero")}
        rec, nb = decode_int_group(spec, sub, device)
    elif fmt in ("head_mixed", "col_mixed"):
        rows, cols = _shape_pair(spec)
        rec = torch.empty((rows, cols), dtype=torch.float32, device=device)
        nb = 0
        offset = 0
        by_row = fmt == "head_mixed"
        tag = "h" if by_row else "c"
        total = rows if by_row else cols
        for idx, raw_part in enumerate(sequence(spec["parts"])):
            part = record(raw_part)
            p_rows, p_cols = _shape_pair(part)
            span = p_rows if by_row else p_cols
            part_ref = (
                ref_weight[offset : offset + span]
                if by_row
                else ref_weight[:, offset : offset + span]
            )
            part_nb_ref = int(round(ref_bytes * (span / total)))
            part_rec, part_nb = decode_matrix(
                part, tensors, f"{prefix}{tag}{idx}_", part_ref, part_nb_ref, device
            )
            if by_row:
                rec[offset : offset + span] = part_rec
            else:
                rec[:, offset : offset + span] = part_rec
            nb += part_nb
            offset += span
        if offset != total:
            raise ValueError(f"{fmt} parts do not cover matrix extent")
    else:
        raise ValueError(f"unsupported WSP matrix format: {fmt}")
    raw_addons = spec.get("addons")
    if raw_addons is not None and record(raw_addons).get("sparse_outliers") is True:
        rec, add_nb = apply_sparse_residuals(rec, tensors, prefix, device)
        nb += add_nb
    if not bool(torch.isfinite(rec).all()):
        raise ValueError(f"nonfinite reconstructed tensor for {prefix}")
    return rec, nb


def save_package(package_dir: Path, manifest: Record, tensors: Mapping[str, Tensor]) -> Path:
    package_dir.mkdir(parents=True, exist_ok=True)
    clean_tensors: dict[str, Tensor] = {}
    tensor_digests: Record = {}
    for key in sorted(tensors):
        clean = tensors[key].detach().cpu().contiguous()
        clean_tensors[key] = clean
        tensor_digests[key] = tensor_sha256(clean)
    out_manifest: Record = dict(manifest)
    out_manifest["schema"] = WSP_PACKAGE_SCHEMA
    out_manifest["tensor_digests"] = tensor_digests
    fd, tmp_name = tempfile.mkstemp(prefix="tmp-tensors-", suffix=".pt", dir=package_dir)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as sink:
            torch.save(clean_tensors, sink)
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp_path, package_dir / "tensors.pt")
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    write_json(package_dir / "manifest.json", out_manifest, indent=2)
    return package_dir


def load_package(package_dir: Path) -> tuple[Record, dict[str, Tensor]]:
    manifest = read_json(package_dir / "manifest.json")
    if manifest.get("schema") != WSP_PACKAGE_SCHEMA:
        raise ValueError("unsupported WSP package schema")
    raw_loaded = cast(
        object,
        torch.load(package_dir / "tensors.pt", map_location="cpu", weights_only=True),
    )
    loaded = record(raw_loaded)
    digests = record(manifest["tensor_digests"])
    tensors: dict[str, Tensor] = {}
    for key, value in loaded.items():
        if not torch.is_tensor(value):
            raise ValueError(f"non-tensor entry in package: {key}")
        tensors[key] = value
    for key, expected in digests.items():
        if key not in tensors:
            raise ValueError(f"missing package tensor: {key}")
        if tensor_sha256(tensors[key]) != string(expected):
            raise ValueError(f"tensor digest mismatch: {key}")
    return manifest, tensors
