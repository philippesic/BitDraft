#!/usr/bin/env python3
"""Inspect safetensors headers, quantization layouts, and cross-artifact compatibility."""

from __future__ import annotations

import collections
import json
import pathlib
import struct
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def read_safetensors_header(path: pathlib.Path) -> tuple[int, int, dict[str, Any]]:
    fsize = path.stat().st_size
    with path.open("rb") as f:
        header_len_raw = f.read(8)
        if len(header_len_raw) != 8:
            raise ValueError(f"{path.name}: file shorter than 8 bytes")
        (header_len,) = struct.unpack("<Q", header_len_raw)
        if 8 + header_len > fsize:
            raise ValueError(f"{path.name}: header_len {header_len} exceeds file size {fsize}")
        header = json.loads(f.read(header_len).decode("utf-8"))
    return fsize, header_len, header


def inspect_safetensors_dir(rel_dir: str) -> dict[str, Any]:
    d = ROOT / rel_dir
    files = sorted(d.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {d}")

    index_path = d / "model.safetensors.index.json"
    index_map: dict[str, str] | None = None
    if index_path.exists():
        index_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")

    all_tensors: dict[str, dict[str, Any]] = {}
    shard_summaries: list[dict[str, Any]] = []
    dtype_counts: collections.Counter[str] = collections.Counter()
    dtype_bytes: collections.Counter[str] = collections.Counter()
    group_bytes: collections.Counter[str] = collections.Counter()
    group_counts: collections.Counter[str] = collections.Counter()
    metadata_seen: dict[str, Any] = {}
    errors: list[str] = []

    for sf in files:
        fsize, hlen, header = read_safetensors_header(sf)
        data_base = 8 + hlen
        data_size = fsize - data_base
        meta = header.pop("__metadata__", None)
        if meta is not None:
            metadata_seen[sf.name] = meta

        max_end = 0
        t_count = 0
        for name, info in header.items():
            t_count += 1
            dtype = info["dtype"]
            shape = info["shape"]
            start, end = info["data_offsets"]
            nbytes = end - start
            if start < 0 or end < start or end > data_size:
                errors.append(f"{sf.name}:{name} invalid offsets [{start}, {end}] vs data_size {data_size}")
            if end > max_end:
                max_end = end
            numel = 1
            for dim in shape:
                numel *= dim
            if dtype in DTYPE_BYTES and numel * DTYPE_BYTES[dtype] != nbytes:
                errors.append(
                    f"{sf.name}:{name} byte mismatch: {numel}*{DTYPE_BYTES[dtype]} != {nbytes}"
                )
            if name in all_tensors:
                errors.append(f"duplicate tensor {name}")
            all_tensors[name] = {
                "shard": sf.name,
                "dtype": dtype,
                "shape": shape,
                "nbytes": nbytes,
            }
            dtype_counts[dtype] += 1
            dtype_bytes[dtype] += nbytes

            # Categorize bytes
            if name.startswith("model.vision_") or name.startswith("vision_"):
                grp = "vision"
            elif "embed_tokens" in name:
                grp = "embed_tokens"
            elif "lm_head" in name:
                grp = "lm_head"
            elif ".self_attn." in name:
                grp = "text_attn"
            elif ".mlp." in name:
                grp = "text_mlp"
            elif "candidate_selector" in name:
                grp = "candidate_selector"
            elif "conv" in name:
                grp = "dflash_conv"
            elif name.startswith("fc."):
                grp = "dflash_fc"
            elif "norm" in name:
                grp = "norms"
            else:
                grp = "other"
            group_bytes[grp] += nbytes
            group_counts[grp] += 1

        if max_end != data_size:
            errors.append(f"{sf.name}: max_end {max_end} != data_size {data_size}")

        shard_summaries.append(
            {
                "file": sf.name,
                "file_bytes": fsize,
                "header_bytes": hlen,
                "data_bytes": data_size,
                "tensor_count": t_count,
            }
        )

    index_match = None
    if index_map is not None:
        idx_keys = set(index_map.keys())
        actual_keys = set(all_tensors.keys())
        missing = sorted(idx_keys - actual_keys)
        extra = sorted(actual_keys - idx_keys)
        wrong_shard = [
            k for k in (idx_keys & actual_keys) if index_map[k] != all_tensors[k]["shard"]
        ]
        index_match = {
            "exact_match": not (missing or extra or wrong_shard),
            "missing_count": len(missing),
            "extra_count": len(extra),
            "wrong_shard_count": len(wrong_shard),
        }
        if not index_match["exact_match"]:
            errors.append(f"index mismatch: {index_match}")

    return {
        "dir": rel_dir,
        "shard_count": len(files),
        "tensor_count": len(all_tensors),
        "total_file_bytes": sum(s["file_bytes"] for s in shard_summaries),
        "total_data_bytes": sum(s["data_bytes"] for s in shard_summaries),
        "metadata": metadata_seen,
        "shards": shard_summaries,
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "dtype_bytes": dict(sorted(dtype_bytes.items())),
        "group_counts": dict(sorted(group_counts.items())),
        "group_bytes": dict(sorted(group_bytes.items())),
        "index_match": index_match,
        "errors": errors,
        "tensors": all_tensors,
    }


def main() -> int:
    nv_tgt = inspect_safetensors_dir("Muse-Glimmer-1.5-30B-NVFP4")
    nv_asst = inspect_safetensors_dir("Muse-Glimmer-1.5-30B-NVFP4-assistant")
    bf_asst = inspect_safetensors_dir("Muse-Glimmer-1.5-30B-assistant")

    # Cross-check assistant NVFP4 vs BF16 tensor shapes
    bf_names = set(bf_asst["tensors"].keys())
    nv_names = set(nv_asst["tensors"].keys())
    nv_weights_only = {k for k in nv_names if not k.endswith(("_scale", "_scale_2", "input_scale"))}
    asst_cross = {
        "bf16_tensor_count": len(bf_names),
        "nvfp4_tensor_count": len(nv_names),
        "nvfp4_non_scale_count": len(nv_weights_only),
        "base_names_exact_match": bf_names == nv_weights_only,
        "only_in_bf16": sorted(bf_names - nv_weights_only),
        "only_in_nvfp4_base": sorted(nv_weights_only - bf_names),
        "quantized_nvfp4_tensors": sorted(
            k for k in nv_weights_only if f"{k}_scale" in nv_names
        ),
        "unquantized_in_nvfp4_assistant": sorted(
            k for k in nv_weights_only if f"{k}_scale" not in nv_names
        ),
    }

    # Check shape relationships (packed U8 NVFP4 halves last dim)
    shape_checks: list[dict[str, Any]] = []
    for k in sorted(bf_names & nv_weights_only):
        binfo = bf_asst["tensors"][k]
        ninfo = nv_asst["tensors"][k]
        is_q = f"{k}_scale" in nv_names
        if is_q:
            expected_shape = list(binfo["shape"][:-1]) + [binfo["shape"][-1] // 2]
            ok = ninfo["shape"] == expected_shape and ninfo["dtype"] == "U8"
            sinfo = nv_asst["tensors"][f"{k}_scale"]
            s2info = nv_asst["tensors"].get(f"{k}_scale_2")
            scale_expected = list(binfo["shape"][:-1]) + [binfo["shape"][-1] // 16]
            ok_s = sinfo["shape"] == scale_expected and sinfo["dtype"] == "F8_E4M3"
            ok_s2 = s2info is not None and s2info["dtype"] == "F32"
            if not (ok and ok_s and ok_s2):
                shape_checks.append(
                    {"tensor": k, "bf": binfo, "nv": ninfo, "s": sinfo, "s2": s2info}
                )
        else:
            if binfo["shape"] != ninfo["shape"] or binfo["dtype"] != ninfo["dtype"]:
                shape_checks.append({"tensor": k, "bf": binfo, "nv": ninfo})
    asst_cross["shape_and_dtype_mismatches"] = shape_checks

    # Spot-check key target tensor shapes (embed_tokens, lm_head, layer 0 attn & mlp, vision layer 0)
    sample_target_keys = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight_scale",
        "model.language_model.embed_tokens.weight_scale_2",
        "lm_head.weight",
        "lm_head.weight_scale",
        "lm_head.weight_scale_2",
        "model.language_model.norm.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight_scale",
        "model.language_model.layers.0.self_attn.q_proj.weight_scale_2",
        "model.language_model.layers.0.self_attn.k_proj.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",
        "model.language_model.layers.0.self_attn.gate_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight_scale",
        "model.language_model.layers.0.mlp.gate_proj.weight_scale_2",
        "model.language_model.layers.0.mlp.gate_proj.input_scale",
        "model.language_model.layers.0.mlp.up_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.vision_tower.layers.0.attn.q_proj.weight",
        "model.vision_tower.layers.0.attn.q_proj.weight_scale_inv",
        "model.vision_tower.layers.0.mlp.fc1.weight",
        "model.vision_tower.layers.0.mlp.fc1.weight_scale",
        "model.vision_tower.layers.0.mlp.fc1.weight_scale_2",
        "model.vision_tower.layers.0.mlp.fc2.weight",
        "model.vision_tower.layers.0.mlp.fc2.weight_scale_inv",
        "model.vision_projection.weight",
    ]
    target_samples = {
        k: nv_tgt["tensors"].get(k) for k in sample_target_keys if k in nv_tgt["tensors"]
    }

    sample_asst_keys = [
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
        "layers.0.attention_conv.base_kernel",
        "layers.0.attention_conv.kernel_projection.weight",
        "layers.0.mlp_conv.base_kernel",
        "layers.0.mlp_conv.kernel_projection.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
        "layers.0.self_attn.v_proj.weight",
        "layers.0.self_attn.o_proj.weight",
        "layers.0.mlp.gate_proj.weight",
        "layers.0.mlp.up_proj.weight",
        "layers.0.mlp.down_proj.weight",
    ]
    asst_samples = {
        k: {"bf16": bf_asst["tensors"].get(k), "nvfp4": nv_asst["tensors"].get(k)}
        for k in sample_asst_keys
    }

    # Check shared-weight compatibility: assistant has NO embed_tokens and NO lm_head
    summary = {
        "nvfp4_target": {k: v for k, v in nv_tgt.items() if k != "tensors"},
        "nvfp4_assistant": {k: v for k, v in nv_asst.items() if k != "tensors"},
        "bf16_assistant": {k: v for k, v in bf_asst.items() if k != "tensors"},
        "assistant_nvfp4_vs_bf16": asst_cross,
        "target_sample_tensors": target_samples,
        "assistant_sample_tensors": asst_samples,
    }
    out_path = ROOT / "INSPECTION.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "nvfp4_target_errors": nv_tgt["errors"],
        "nvfp4_assistant_errors": nv_asst["errors"],
        "bf16_assistant_errors": bf_asst["errors"],
        "nvfp4_target_groups_gib": {k: round(v / (1024**3), 4) for k, v in nv_tgt["group_bytes"].items()},
        "nvfp4_target_dtypes": nv_tgt["dtype_counts"],
        "nvfp4_assistant_groups_mib": {k: round(v / (1024**2), 2) for k, v in nv_asst["group_bytes"].items()},
        "bf16_assistant_groups_mib": {k: round(v / (1024**2), 2) for k, v in bf_asst["group_bytes"].items()},
        "assistant_base_names_exact_match": asst_cross["base_names_exact_match"],
        "assistant_shape_mismatches": len(asst_cross["shape_and_dtype_mismatches"]),
        "nvfp4_assistant_quantized_count": len(asst_cross["quantized_nvfp4_tensors"]),
        "nvfp4_assistant_unquantized_count": len(asst_cross["unquantized_in_nvfp4_assistant"]),
    }, indent=2))
    has_err = bool(
        nv_tgt["errors"]
        or nv_asst["errors"]
        or bf_asst["errors"]
        or not asst_cross["base_names_exact_match"]
        or asst_cross["shape_and_dtype_mismatches"]
    )
    return 1 if has_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
