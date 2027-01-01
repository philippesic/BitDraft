from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import gguf
import numpy as np

from bitdraft.glimmer.trainer.dflash2_gguf import stream_dflash2_gguf
from bitdraft.io import canonical_json, sha256_bytes, sha256_file, write_json
from bitdraft.model.export import ExportTensor
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf
from bitdraft.model.weights import NativeArray

from .glimmer_fit import DEV, DEV_SHA

LOOKUPS = {"selector_predecessor.weight", "selector_successor.weight"}
PROJECTIONS = {f"blk.{i}.{part}_conv_proj.weight" for i in range(5) for part in ("attn", "ffn")}


def convert(name: str, data: NativeArray, kind: str) -> tuple[ExportTensor, float]:
    if (
        kind not in {"Q8_0", "Q4_0"}
        or data.ndim != 2
        or data.dtype != np.uint8
        or data.shape[1] % 64
    ):
        raise ValueError("expected complete BF16 rows and a supported quantizer")
    dst = gguf.GGMLQuantizationType[kind]
    chunks = []
    error = 0.0
    norm = 0.0
    for i in range(0, len(data), 1024):
        values = gguf.dequantize(data[i : i + 1024], gguf.GGMLQuantizationType.BF16)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite input")
        codes = gguf.quantize(values, dst)
        reconstructed = gguf.dequantize(codes, dst)
        error += float(np.square(values - reconstructed).sum(dtype=np.float64))
        norm += float(np.square(values).sum(dtype=np.float64))
        chunks.append(codes)
    if norm <= 0 or not 0 <= error / norm < 0.1:
        raise ValueError("auxiliary reconstruction failed")
    return ExportTensor(name, cast(NativeArray, np.concatenate(chunks)), dst, kind), (
        error / norm
    ) ** 0.5


def export(out: Path, projection: str) -> None:
    if projection not in ("BF16", "Q8_0", "Q4_0") or sha256_file(DEV) != DEV_SHA:
        raise ValueError("expected pinned Dev and supported projection type")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "dev.gguf"
    plan = {k: "Q8_0" for k in LOOKUPS}
    if projection != "BF16":
        plan.update({k: projection for k in PROJECTIONS})
    recipe = sha256_bytes(canonical_json([DEV_SHA, plan]))
    errors = {}
    with open_gguf(DEV) as reader:
        writer = FastGGUFWriter(None, "dflash")
        writer.copy_fields(reader, skip={"general.architecture"})
        writer.add_string("dflash.w1ax.config_hash", recipe)
        tensors = []
        for t in reader.tensors:
            if t.name not in plan:
                tensors.append(ExportTensor(t.name, t.data, t.tensor_type, t.tensor_type.name))
                continue
            if t.tensor_type.name != "BF16":
                raise ValueError("source type mismatch")
            tensor, err = convert(t.name, t.data, plan[t.name])
            errors[t.name] = err
            tensors.append(tensor)
        if set(errors) != set(plan):
            raise ValueError("missing auxiliary tensor")
        stream_dflash2_gguf(path, writer, tensors)
    report = dict(
        source=DEV_SHA,
        recipe=recipe,
        sha256=sha256_file(path),
        size=path.stat().st_size,
        types=plan,
        relative_errors=errors,
    )
    write_json(out / "report.json", report)
    print(
        projection,
        len(errors),
        max(errors.values()),
        path.stat().st_size,
        report["sha256"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for tpe in ("BF16", "Q8_0", "Q4_0"):
        export(args.output / tpe, tpe)
    print("AUX PASS")
