#!/usr/bin/env python3
from __future__ import annotations

import collections
import json
import pathlib
import sys
from typing import Any

from gguf import GGUFReader

OUT_DIR = pathlib.Path(__file__).resolve().parent
GGUF_PATH = OUT_DIR / "models" / "Muse-Glimmer-1.5-30B-NVFP4.gguf"
OUT_JSON = OUT_DIR / "gguf_inspection.json"


def kv_value(reader: GGUFReader, key: str) -> Any:
    field = reader.fields.get(key)
    if field is None:
        return None
    if len(field.types) == 1:
        val = field.contents()
        if isinstance(val, (bytes, bytearray)):
            return val.decode("utf-8", errors="replace")
        return val
    return field.contents()


def main() -> int:
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else GGUF_PATH
    reader = GGUFReader(str(path), "r")

    dtype_counts: collections.Counter[str] = collections.Counter()
    dtype_bytes: collections.Counter[str] = collections.Counter()
    group_counts: collections.Counter[str] = collections.Counter()
    group_bytes: collections.Counter[str] = collections.Counter()
    layer_bytes: collections.Counter[int] = collections.Counter()
    special_tensors: dict[str, dict[str, Any]] = {}

    for t in reader.tensors:
        tname = t.name
        tname_type = t.tensor_type.name
        nbytes = int(t.n_bytes)
        dtype_counts[tname_type] += 1
        dtype_bytes[tname_type] += nbytes

        if tname.startswith("token_embd."):
            grp = "token_embd"
        elif tname.startswith("output."):
            grp = "output_head"
        elif tname.startswith("output_norm."):
            grp = "output_norm"
        elif tname.startswith("blk."):
            parts = tname.split(".")
            bid = int(parts[1])
            layer_bytes[bid] += nbytes
            if ".attn_" in tname:
                grp = "blk_attn"
            elif ".ffn_" in tname:
                grp = "blk_ffn"
            else:
                grp = "blk_other"
        else:
            grp = "other"

        group_counts[grp] += 1
        group_bytes[grp] += nbytes

        if (
            tname.startswith(("token_embd.", "output.", "output_norm."))
            or tname.startswith("blk.0.")
        ):
            special_tensors[tname] = {
                "type": tname_type,
                "shape": [int(x) for x in t.shape],
                "n_bytes": nbytes,
                "mib": round(nbytes / (1024**2), 3),
            }

    arch = kv_value(reader, "general.architecture")
    meta_keys = [
        "general.architecture",
        "general.name",
        "general.quantization_version",
        "general.file_type",
        f"{arch}.block_count",
        f"{arch}.context_length",
        f"{arch}.embedding_length",
        f"{arch}.feed_forward_length",
        f"{arch}.attention.head_count",
        f"{arch}.attention.head_count_kv",
        f"{arch}.attention.key_length",
        f"{arch}.attention.value_length",
        f"{arch}.attention.sliding_window",
        f"{arch}.attention.sliding_window_pattern",
        f"{arch}.rope.freq_base",
        f"{arch}.final_logit_softcapping",
        f"{arch}.logit_scale",
    ]
    metadata = {k: kv_value(reader, k) for k in meta_keys if kv_value(reader, k) is not None}

    per_layer_mib = {str(k): round(v / (1024**2), 3) for k, v in sorted(layer_bytes.items())}
    avg_layer_mib = (
        round(sum(layer_bytes.values()) / max(len(layer_bytes), 1) / (1024**2), 3)
        if layer_bytes
        else 0.0
    )

    summary = {
        "file": str(path),
        "file_size_bytes": path.stat().st_size,
        "file_size_mib": round(path.stat().st_size / (1024**2), 2),
        "tensor_count": len(reader.tensors),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "dtype_mib": {k: round(v / (1024**2), 2) for k, v in sorted(dtype_bytes.items())},
        "group_counts": dict(sorted(group_counts.items())),
        "group_mib": {k: round(v / (1024**2), 2) for k, v in sorted(group_bytes.items())},
        "num_layers": len(layer_bytes),
        "avg_layer_mib": avg_layer_mib,
        "all_layers_mib": round(sum(layer_bytes.values()) / (1024**2), 2),
        "metadata": metadata,
        "special_tensors": special_tensors,
        "per_layer_mib_sample": {
            "blk.0": per_layer_mib.get("0"),
            "blk.1": per_layer_mib.get("1"),
            "blk.51": per_layer_mib.get("51"),
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
