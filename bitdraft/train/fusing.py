import hashlib
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from bitdraft.data.protection import has_heldout_record_identity
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    canonical_json,
    file_ref,
    fsync_dir,
    read_json,
    rebase_ref,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    string,
    write_json,
)
from bitdraft.model.w1m import Geometry
from bitdraft.model.weights import load_fc
from bitdraft.train.dataset import FUSED_SEMANTICS, TAP_SEMANTICS, TAPS, FeatureArray


def _fuse_record(
    row: Record,
    source_root: Path,
    cell_dir: Path,
    operand: Tensor,
    fusion_sha256: str,
    hidden: int,
    out_half: bool,
    chunk_rows: int,
) -> tuple[Record, Record]:
    meta_path = resolve_ref(row["metadata"], source_root, verify=True)
    metadata = read_json(meta_path)
    if metadata.get("taps") != list(TAPS) or metadata.get("feature_semantics") != TAP_SEMANTICS:
        raise ValueError("fused conversion requires eight-tap source captures")
    source_dtype = string(metadata.get("feature_dtype", "float32"))
    if source_dtype not in ("float16", "float32"):
        raise ValueError("unsupported source feature dtype")
    source_half = source_dtype == "float16"
    src_width = 2 if source_half else 4
    suffix = "f16" if source_half else "f32"
    by_name: dict[str, Path] = {}
    for item in sequence(row["files"]):
        path = resolve_ref(item, source_root, verify=True)
        if path.name in by_name:
            raise ValueError("duplicate capture filenames")
        by_name[path.name] = path
    tap_paths: list[Path] = []
    for tap in TAPS:
        name = f"layer-{tap}.{suffix}"
        if name not in by_name:
            raise ValueError("eight-tap source lacks " + name)
        tap_paths.append(by_name.pop(name))
    if any(name.startswith("layer-") for name in by_name):
        raise ValueError("source record mixes feature formats")
    count = len(sequence(metadata["input_tokens"]))
    if any(path.stat().st_size != count * hidden * src_width for path in tap_paths):
        raise ValueError("eight-tap source geometry mismatch")
    cell_dir.mkdir(parents=True, exist_ok=True)
    out_name = "fused.f16" if out_half else "fused.f32"
    out_path = cell_dir / out_name
    device = operand.device
    error_sq = norm_sq = max_abs = 0.0
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=cell_dir)
    tmp_path = Path(tmp_name)
    handles = [path.open("rb", buffering=0) for path in tap_paths]
    try:
        with os.fdopen(fd, "wb") as sink, torch.no_grad():
            for start in range(0, count, chunk_rows):
                take = min(chunk_rows, count - start)
                size = take * hidden * src_width
                parts: list[Tensor] = []
                for handle in handles:
                    data = handle.read(size)
                    if len(data) != size:
                        raise ValueError("source feature file ended early")
                    parts.append(
                        torch.frombuffer(
                            bytearray(data),
                            dtype=torch.float16 if source_half else torch.float32,
                        ).view(take, hidden)
                    )
                stacked = torch.stack(parts, dim=1).reshape(take, -1)
                fused = torch.nn.functional.linear(stacked.to(device).float(), operand).cpu()
                stored = fused.half() if out_half else fused
                if not bool(torch.isfinite(fused).all()) or not bool(torch.isfinite(stored).all()):
                    raise ValueError("nonfinite fused value or FP16 overflow")
                delta = stored.double() - fused.double()
                error_sq += float(delta.square().sum())
                norm_sq += float(fused.double().square().sum())
                max_abs = max(max_abs, float(delta.abs().max()))
                encoded = cast(FeatureArray, stored.numpy())
                sink.write(encoded.tobytes())
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp_path, out_path)
        fsync_dir(out_path.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        for handle in handles:
            handle.close()
    relative_l2 = math.sqrt(error_sq / norm_sq) if norm_sq else 0.0
    files: list[Record] = [file_ref(out_path, cell_dir.parent)]
    for name, src_path in sorted(by_name.items()):
        dest = cell_dir / name
        if name == "token-stream.json":
            stream = read_json(src_path)
            origin = record(stream.get("origin", {}))
            if "source_metadata" in origin:
                origin["source_metadata"] = rebase_ref(
                    origin["source_metadata"], cell_dir, source=src_path.parent
                )
            payload = canonical_json(stream)
        else:
            payload = src_path.read_bytes()
        atomic_write_bytes(dest, payload)
        files.append(file_ref(dest, cell_dir.parent))
    replay = record(metadata.get("token_replay", {}))
    if "source_metadata" in replay:
        replay["source_metadata"] = rebase_ref(
            replay["source_metadata"], cell_dir, source=meta_path.parent
        )
    if "raw_capture" in metadata:
        metadata["raw_capture"] = rebase_ref(
            metadata["raw_capture"], cell_dir, source=meta_path.parent
        )
    fused_meta = metadata | {
        "feature_semantics": FUSED_SEMANTICS,
        "feature_dtype": "float16" if out_half else "float32",
        "feature_shape": [count, hidden],
        "fusion_sha256": fusion_sha256,
        "fused_source": {
            "metadata": file_ref(meta_path, cell_dir),
            "features": [file_ref(path, cell_dir) for path in tap_paths],
            "feature_dtype": source_dtype,
        },
    }
    fused_meta_path = cell_dir / "fused-metadata.json"
    atomic_write_bytes(fused_meta_path, canonical_json(fused_meta))
    measurement: Record = {
        "id": string(row["id"]),
        "tokens": count,
        "relative_l2": relative_l2,
        "max_absolute": max_abs,
        "converted": file_ref(out_path, cell_dir),
    }
    meas_path = atomic_write_bytes(
        cell_dir / "fusion-measurement.json", canonical_json(measurement)
    )
    files.append(file_ref(meas_path, cell_dir.parent))
    converted = dict(row) | {"metadata": file_ref(fused_meta_path, cell_dir.parent), "files": files}
    return converted, measurement


def _check_corpus_identities(corpus: Record) -> None:
    for item in sequence(corpus["records"]):
        if has_heldout_record_identity(record(item)):
            raise ValueError("protected identity refused in corpus fusion")


def _fuse_single(
    source_path: Path,
    dest_dir: Path,
    operand: Tensor,
    fusion_desc: Record,
    fusion_sha256: str,
    hidden: int,
    out_half: bool,
    chunk_rows: int,
    measurements: list[Record],
    output_root: Path,
) -> Path:
    corpus = read_json(source_path)
    if corpus.get("schema") != 1:
        raise ValueError("fused conversion reads corpus-v1 manifests")
    dest_dir.mkdir(parents=True, exist_ok=True)
    rows: list[Record] = []
    for item in sequence(corpus["records"]):
        row = record(item)
        if has_heldout_record_identity(row):
            raise ValueError("protected identity refused in corpus fusion")
        if row.get("role") != "train":
            if "metadata" in row:
                meta = resolve_ref(row["metadata"], source_path.parent, verify=True)
                row = row | {"metadata": file_ref(meta, dest_dir)}
            if "files" in row:
                row["files"] = [
                    rebase_ref(ref, dest_dir, source=source_path.parent)
                    for ref in sequence(row["files"])
                ]
            rows.append(row)
            continue
        cell = dest_dir / sha256_bytes(string(row["id"]).encode("utf-8"))
        converted, measurement = _fuse_record(
            row,
            source_path.parent,
            cell,
            operand,
            fusion_sha256,
            hidden,
            out_half,
            chunk_rows,
        )
        rows.append(converted)
        measurements.append(
            measurement
            | {"converted": rebase_ref(measurement["converted"], output_root, source=cell)}
        )
    manifest: Record = {
        "schema": "fused-corpus-v1",
        "target_sha256": corpus["target_sha256"],
        "protected": corpus["protected"],
        "expected_train": corpus["expected_train"],
        "fusion": fusion_desc
        | {
            "frozen_baseline": rebase_ref(
                fusion_desc["frozen_baseline"], dest_dir, source=output_root
            )
        },
        "source": file_ref(source_path, dest_dir),
        "records": rows,
    }
    out_manifest = dest_dir / "corpus.json"
    atomic_write_bytes(out_manifest, canonical_json(manifest))
    return out_manifest


def fuse_corpus(
    corpus_path: Path,
    baseline_path: Path,
    output_dir: Path,
    dtype: str = "f16",
    rows: int = 1024,
    device: str = "cuda",
    geometry: Geometry | None = None,
) -> Record:
    if dtype not in ("f16", "float16", "f32", "float32"):
        raise ValueError("fused dtype must be f16/float16 or f32/float32")
    if not 1 <= rows <= 8192 or device not in ("cpu", "cuda"):
        raise ValueError("invalid chunk rows or device")
    if output_dir.exists():
        raise ValueError("fused output directory must be new")
    out_half = dtype in ("f16", "float16")
    cfg = Geometry() if geometry is None else geometry
    source_path = corpus_path.resolve()
    raw = read_json(source_path)
    schema = raw.get("schema")
    if schema not in (1, "corpus-mixture-v1"):
        raise ValueError("fuse_corpus reads corpus-v1 or corpus-mixture-v1 inputs")
    if schema == "corpus-mixture-v1":
        for item in sequence(raw["components"]):
            comp = record(item)
            if comp.get("kind") != "corpus-v1":
                raise ValueError("corpus-mixture-v1 requires corpus-v1 components")
            comp_path = resolve_ref(comp["source"], source_path.parent, verify=True)
            _check_corpus_identities(read_json(comp_path))
    else:
        _check_corpus_identities(raw)
    operand, fusion_sha256 = load_fc(baseline_path, cfg)
    operand = operand.to(device).float()
    fusion_desc: Record = {
        "sha256": fusion_sha256,
        "operand": "fusion.operand",
        "shape": list(operand.shape),
        "frozen_format": "baseline-k",
        "frozen_baseline": file_ref(baseline_path),
    }
    portable_fusion = fusion_desc | {
        "frozen_baseline": rebase_ref(fusion_desc["frozen_baseline"], output_dir)
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    measurements: list[Record] = []
    if schema == "corpus-mixture-v1":
        produced: list[Path] = []
        for idx, item in enumerate(sequence(raw["components"])):
            comp = record(item)
            if comp.get("kind") != "corpus-v1":
                raise ValueError("corpus-mixture-v1 requires corpus-v1 components")
            comp_path = resolve_ref(comp["source"], source_path.parent, verify=True)
            produced.append(
                _fuse_single(
                    comp_path,
                    output_dir / f"component-{idx}",
                    operand,
                    portable_fusion,
                    fusion_sha256,
                    cfg.hidden,
                    out_half,
                    rows,
                    measurements,
                    output_dir,
                )
            )
        mixture_manifest: Record = {
            "schema": "fused-mixture-v1",
            "protected": raw.get("protected", []),
            "target_sha256": raw["target_sha256"],
            "fusion": portable_fusion,
            "source": file_ref(source_path, output_dir),
            "components": [
                {"kind": "fused-corpus-v1", "source": file_ref(path, output_dir)}
                for path in produced
            ],
        }
        out_manifest = output_dir / "mixture.json"
        atomic_write_bytes(out_manifest, canonical_json(mixture_manifest))
        corpus_format = "fused-mixture-v1"
    else:
        out_manifest = _fuse_single(
            source_path,
            output_dir,
            operand,
            portable_fusion,
            fusion_sha256,
            cfg.hidden,
            out_half,
            rows,
            measurements,
            output_dir,
        )
        corpus_format = "fused-corpus-v1"
    write_json(output_dir / "measurements.json", {"arrays": measurements})
    max_rel_l2 = max((float(cast(float, m["relative_l2"])) for m in measurements), default=0.0)
    total_bytes = sum(int(cast(int, record(m["converted"])["bytes"])) for m in measurements)
    result: Record = {
        "status": "converted",
        "corpus_format": corpus_format,
        "corpus": file_ref(out_manifest),
        "fusion": fusion_desc,
        "fused_dtype": "float16" if out_half else "float32",
        "device": device,
        "rows": rows,
        "arrays": len(measurements),
        "feature_bytes": total_bytes,
        "maximum_relative_l2": max_rel_l2,
    }
    write_json(
        output_dir / "result.json",
        result | {"corpus": rebase_ref(result["corpus"], output_dir), "fusion": portable_fusion},
    )
    return result


def fuse_stream_cell(
    record_id: str,
    output_root: Path,
    raw_dir: Path,
    metadata: Record,
    operand: Tensor,
    fusion_sha256: str,
    hidden: int,
    out_half: bool,
    chunk_rows: int,
    *,
    discard_raw: bool = True,
) -> tuple[Record, Record]:
    if metadata.get("taps") != list(TAPS) or metadata.get("feature_semantics") != TAP_SEMANTICS:
        raise ValueError("fused conversion requires eight-tap source captures")
    source_dtype = string(metadata.get("feature_dtype", "float32"))
    if source_dtype not in ("float16", "float32"):
        raise ValueError("unsupported source feature dtype")
    source_half = source_dtype == "float16"
    src_width = 2 if source_half else 4
    suffix = "f16" if source_half else "f32"
    tap_paths = [raw_dir / f"layer-{tap}.{suffix}" for tap in TAPS]
    count = len(sequence(metadata["input_tokens"]))
    for path in tap_paths:
        if not path.is_file() or path.stat().st_size != count * hidden * src_width:
            raise ValueError("eight-tap source missing or geometry mismatch: " + path.name)
    cell_dir = output_root / sha256_bytes(record_id.encode("utf-8"))
    cell_dir.mkdir(parents=True, exist_ok=True)
    out_name = "fused.f16" if out_half else "fused.f32"
    out_path = cell_dir / out_name
    device = operand.device
    error_sq = norm_sq = max_abs = 0.0
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=cell_dir)
    tmp_path = Path(tmp_name)
    handles = [path.open("rb", buffering=0) for path in tap_paths]
    hashers = [hashlib.sha256() for _ in tap_paths]
    try:
        with os.fdopen(fd, "wb") as sink, torch.no_grad():
            for start in range(0, count, chunk_rows):
                take = min(chunk_rows, count - start)
                size = take * hidden * src_width
                parts: list[Tensor] = []
                for handle, hasher in zip(handles, hashers, strict=True):
                    data = handle.read(size)
                    if len(data) != size:
                        raise ValueError("source feature file ended early")
                    hasher.update(data)
                    parts.append(
                        torch.frombuffer(
                            bytearray(data),
                            dtype=torch.float16 if source_half else torch.float32,
                        ).view(take, hidden)
                    )
                stacked = torch.stack(parts, dim=1).reshape(take, -1)
                fused = torch.nn.functional.linear(stacked.to(device).float(), operand).cpu()
                stored = fused.half() if out_half else fused
                if not bool(torch.isfinite(fused).all()) or not bool(torch.isfinite(stored).all()):
                    raise ValueError("nonfinite fused value or FP16 overflow")
                delta = stored.double() - fused.double()
                error_sq += float(delta.square().sum())
                norm_sq += float(fused.double().square().sum())
                max_abs = max(max_abs, float(delta.abs().max()))
                encoded = cast(FeatureArray, stored.numpy())
                sink.write(encoded.tobytes())
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp_path, out_path)
        fsync_dir(out_path.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        for handle in handles:
            handle.close()
    relative_l2 = math.sqrt(error_sq / norm_sq) if norm_sq else 0.0
    files: list[Record] = [file_ref(out_path, output_root)]
    for path in sorted(raw_dir.iterdir()):
        if not path.is_file() or path.name.startswith("layer-"):
            continue
        dest = cell_dir / path.name
        if path.name == "token-stream.json":
            stream = read_json(path)
            origin = record(stream.get("origin", {}))
            if "source_metadata" in origin:
                origin["source_metadata"] = rebase_ref(
                    origin["source_metadata"], cell_dir, source=raw_dir
                )
            payload = canonical_json(stream)
        else:
            payload = path.read_bytes()
        atomic_write_bytes(dest, payload)
        files.append(file_ref(dest, output_root))
    updated = dict(metadata)
    replay_meta = dict(record(updated.get("token_replay", {})))
    if "source_metadata" in replay_meta:
        replay_meta["source_metadata"] = rebase_ref(
            replay_meta["source_metadata"], cell_dir, source=raw_dir
        )
        updated["token_replay"] = replay_meta
    if "raw_capture" in updated:
        if discard_raw and (cell_dir / "capture.json").is_file():
            updated["raw_capture"] = file_ref(cell_dir / "capture.json", cell_dir)
        else:
            updated["raw_capture"] = rebase_ref(updated["raw_capture"], cell_dir, source=raw_dir)
    raw_feature_refs: list[Record] = [
        {
            "path": os.path.relpath(path, cell_dir),
            "sha256": hasher.hexdigest(),
            "bytes": count * hidden * src_width,
        }
        for path, hasher in zip(tap_paths, hashers, strict=True)
    ]
    fused_meta = updated | {
        "feature_semantics": FUSED_SEMANTICS,
        "feature_dtype": "float16" if out_half else "float32",
        "feature_shape": [count, hidden],
        "fusion_sha256": fusion_sha256,
        "fused_source": {
            "features": raw_feature_refs,
            "feature_dtype": source_dtype,
            "discarded_raw": discard_raw,
        },
    }
    fused_meta_path = cell_dir / "fused-metadata.json"
    atomic_write_bytes(fused_meta_path, canonical_json(fused_meta))
    measurement: Record = {
        "id": record_id,
        "tokens": count,
        "relative_l2": relative_l2,
        "max_absolute": max_abs,
        "converted": file_ref(out_path, cell_dir),
    }
    meas_path = atomic_write_bytes(
        cell_dir / "fusion-measurement.json", canonical_json(measurement)
    )
    files.append(file_ref(meas_path, output_root))
    if discard_raw:
        shutil.rmtree(raw_dir)
    return {"metadata": file_ref(fused_meta_path, output_root), "files": files}, measurement
