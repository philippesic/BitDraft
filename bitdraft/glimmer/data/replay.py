from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import IO, cast

import numpy as np
import torch
from torch import Tensor

from bitdraft.clock import now
from bitdraft.config import native_environment
from bitdraft.data.protection import (
    admit_same_purpose_identities,
    canonical_identity,
    has_heldout_identity,
    has_heldout_record_identity,
    protected_names,
)
from bitdraft.data.replay import CaptureProgress, Replies, Stream, _banked_stream
from bitdraft.data.streams import (
    check_shard_provenance,
    shard_binding,
    token_stream,
    verified_shard,
)
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    boolean,
    canonical_json,
    file_ref,
    integer,
    number,
    read_json,
    rebase_ref,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    string,
    write_json,
)
from bitdraft.supervision import capture_supervision, record_names

from .codec import (
    CODEC_DTYPE,
    CODEC_FILENAME,
    DEFAULT_BOOTSTRAP_BYTES,
    DEFAULT_BOOTSTRAP_RECORDS,
    DEFAULT_GROUP_SIZE,
    DEFAULT_POWER,
    RAW_5TAP_CODEC_FILENAME,
    ChannelScaleAccumulator,
    StreamingFusedInt8Writer,
    codec_manifest_block,
    decode_fused_int8_g128,
    encoded_byte_size,
    load_channel_scales,
    load_fc_weight_file,
    measure_roundtrip,
    write_codec_scale_files,
)
from .spec import (
    GLIMMER_FUSED_SEMANTICS,
    GLIMMER_GGUF_TAPS,
    GLIMMER_HF_TARGET_LAYER_IDS,
    GLIMMER_RAW_5TAP_SEMANTICS,
    GLIMMER_TAP_SEMANTICS,
    GlimmerGeometry,
    validate_glimmer_taps,
    validate_non_iq3_target,
)

REPLAY_SCHEMA = "glimmer-token-replay-v1"
STORAGE_MODES = frozenset({"fused_int8", "fused_f16", "raw_5tap_int8", "raw_5tap_f16"})
REPLAY_FIELDS = {
    "schema",
    "binary",
    "target",
    "target_precision",
    "streams",
    "ids",
    "feature_dtype",
    "context",
    "chunk",
    "capture_limit_bytes",
}
REPLAY_OPTIONAL = {
    "strict_greedy",
    "soft_targets",
    "libraries",
    "allow_synthetic_target",
    "taps",
    "hidden_size",
    "num_layers",
    "vocab_size",
    "group_size",
    "command_prefix",
    "device",
    "decode_consistent",
}


def _geometry_from_spec(raw: Record) -> GlimmerGeometry:
    hidden = integer(raw.get("hidden_size", 6656))
    num_layers = integer(raw.get("num_layers", 52))
    vocab_size = integer(raw.get("vocab_size", 202048))
    group_size = integer(raw.get("group_size", DEFAULT_GROUP_SIZE))
    taps = tuple(integer(v) for v in sequence(raw["taps"])) if "taps" in raw else GLIMMER_GGUF_TAPS
    validate_glimmer_taps(
        taps, expected=GLIMMER_GGUF_TAPS, hf_forbidden=GLIMMER_HF_TARGET_LAYER_IDS
    )
    return GlimmerGeometry(
        num_layers=num_layers,
        hidden_size=hidden,
        vocab_size=vocab_size,
        hf_taps=GLIMMER_HF_TARGET_LAYER_IDS,
        gguf_taps=taps,
        group_size=group_size,
    )


def locate_glimmer_streams(
    shards: tuple[Path, ...],
    selected: tuple[str, ...],
    *,
    expected_target_sha256: str,
) -> tuple[dict[str, Stream], set[str]]:
    """Load and authenticate Glimmer token-stream-bank-v1 shards with full exclusion & receipt checks."""
    wanted = set(selected)
    if (
        not wanted
        or len(wanted) != len(selected)
        or any(name in {".", ".."} or Path(name).name != name for name in selected)
    ):
        raise ValueError("unique nonempty replay record IDs required")
    protected: set[str] = {"heldout24"}
    verified_prots: set[Path] = set()
    rows: dict[str, tuple[Record, Path, str]] = {}
    seen_ids: set[str] = set()
    for path in shards:
        manifest = read_json(path)
        if manifest.get("schema") != "token-stream-bank-v1":
            raise ValueError(f"unsupported stream shard schema: {path}")
        if sequence(manifest.get("skipped", [])):
            raise ValueError(f"replay refuses shard with skipped records: {path}")
        if "protection" in manifest:
            prot_path = resolve_ref(manifest["protection"], path.parent, verify=True)
            if prot_path not in verified_prots:
                protected.update(protected_names(prot_path))
                verified_prots.add(prot_path)
        protected.update(string(v).strip() for v in sequence(manifest.get("protected", [])))
        target = string(manifest["target_sha256"])
        if target != expected_target_sha256:
            raise ValueError(
                f"shard target_sha256 {target} differs from replay target {expected_target_sha256}"
            )
        entries = [record(v) for v in sequence(manifest["records"])]
        spec_copy = path.parent.parent / "specification.json"
        if spec_copy.is_file():
            verified_shard(
                path, shard_binding(read_json(spec_copy), [string(r["id"]) for r in entries])
            )
        check_shard_provenance(manifest, entries)
        for row in entries:
            rid = string(row["id"])
            if rid.strip() in seen_ids:
                raise ValueError(f"duplicate record id across replay shards: {rid}")
            seen_ids.add(rid.strip())
            if row["role"] != "train":
                protected.update(record_names(row))
                continue
            if rid in wanted:
                rows[rid] = (row, path, target)
    if set(rows) != wanted:
        missing = sorted(wanted - set(rows))
        raise ValueError(f"replay selection missing from shards: {missing[:5]}")

    found: dict[str, Stream] = {}
    prompts: set[str] = set()
    identities: dict[str, tuple[str, bool]] = {}
    seen_train_ids: set[str] = set()
    for rid, (row, path, target) in rows.items():
        names = record_names(row)
        if (
            row["role"] != "train"
            or row["ancestry"] != "verified"
            or names & protected
            or has_heldout_identity(names)
            or has_heldout_record_identity(row)
        ):
            raise ValueError(f"replay admits unprotected verified TRAIN records only: {rid}")
        item = _banked_stream(row, path)
        if item.target != target:
            raise ValueError(f"stream target disagrees with shard manifest: {rid}")
        prompt_hash = canonical_identity({"tokens": list(item.tokens[: item.prompt_tokens])})
        if prompt_hash in protected or prompt_hash in prompts:
            raise ValueError(f"protected or duplicate tokenized prompt in replay: {rid}")
        prompts.add(prompt_hash)
        admit_same_purpose_identities(
            row, prompt_hash, identities, seen_train_ids, protected, include_messages=False
        )
        found[rid] = item
    return found, protected


@contextmanager
def _glimmer_capture_process(
    argv: list[str],
    libraries: Path,
    log_path: Path,
    *,
    device: str = "cuda",
    consistent: int = 32,
) -> Iterator[tuple[IO[bytes], Replies]]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        env = native_environment(libraries, device=device, consistent=consistent)
        process = subprocess.Popen(
            [sys.executable, "-B", "-m", "bitdraft.runtime.child", str(os.getpid()), *argv],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
            start_new_session=True,
        )
        try:
            if process.stdin is None or process.stdout is None:
                raise ValueError("capture process pipes unavailable")
            replies = Replies(process.stdout)
            ready = replies.receive(180)
            if ready.get("ready") is not True:
                raise ValueError(f"glimmer capture did not become ready: {ready}")
            yield process.stdin, replies
            process.stdin.close()
            if process.wait(timeout=30) != 0:
                raise ValueError(f"glimmer capture exited nonzero; inspect {log_path}")
        finally:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=15)
            if process.stdout is not None and not process.stdout.closed:
                process.stdout.close()


def _checked_glimmer_capture_metadata(
    item: Stream,
    metadata: Record,
    *,
    raw_dtype: str,
    chunk: int,
    target_sha256: str,
    target_precision: str,
    raw_capture_ref: Record,
    geometry: GlimmerGeometry,
    soft: int = 0,
    directory: Path | None = None,
    strict_greedy: bool = True,
) -> Record:
    validate_glimmer_taps(
        metadata.get("taps"),
        expected=geometry.gguf_taps,
        hf_forbidden=geometry.hf_taps,
    )
    if metadata.get("feature_semantics") != GLIMMER_TAP_SEMANTICS:
        raise ValueError("capture feature_semantics mismatch")
    if metadata.get("feature_shape") != [len(item.tokens), geometry.hidden_size]:
        raise ValueError(
            f"capture feature_shape {metadata.get('feature_shape')} != {[len(item.tokens), geometry.hidden_size]}"
        )
    positions = tuple(pos for first, last in item.spans for pos in range(first, last + 1))
    if (
        tuple(integer(v) for v in sequence(metadata["input_tokens"])) != item.tokens
        or tuple(integer(v) for v in sequence(metadata["logit_positions"])) != positions
        or integer(metadata["prompt_tokens"]) != item.prompt_tokens
        or metadata.get("feature_dtype") != raw_dtype
        or metadata.get("supervised_spans") != [list(span) for span in item.spans]
        or record(metadata.get("replay", {})).get("chunk") != chunk
        or len(sequence(metadata["greedy_ids"])) != len(positions)
        or ("soft_targets" in metadata) != bool(soft)
    ):
        raise ValueError(f"replayed capture metadata disagrees with request for {item.row['id']}")

    prov: Record = {
        "source_metadata": file_ref(item.metadata, directory),
        "tokens_sha256": canonical_identity({"tokens": list(item.tokens)}),
    }
    if item.origin is not None:
        eog = {integer(v) for v in sequence(metadata["eog_ids"])}
        answer = item.tokens[item.prompt_tokens :]
        if not eog or min(eog) < 0 or not eog.isdisjoint(answer):
            raise ValueError(
                f"replayed writer answer has missing or interior EOG: {item.row['id']}"
            )
        greedy = [integer(v) for v in sequence(metadata["greedy_ids"])]
        differing = sum(x != y for x, y in zip(answer, greedy[:-1], strict=True))
        eos_ok = greedy[-1] in eog if item.origin["stop_type"] == "eos" else None
        prov.update(
            writer=item.origin,
            differing_tokens=differing,
            eos_agreement=eos_ok,
        )
        if (
            strict_greedy
            and number(item.origin["temperature"]) == 0.0
            and (differing or eos_ok is False)
        ):
            raise ValueError(
                f"strict_greedy violation for {item.row['id']}: differing={differing}, eos_agreement={eos_ok}"
            )
    return metadata | {
        "window_policy": item.policy,
        "raw_capture": raw_capture_ref,
        "target_sha256": target_sha256,
        "target_precision": target_precision,
        "hf_target_layer_ids": list(geometry.hf_taps),
        "token_replay": prov,
    }


def _read_5tap_chunk(
    handles: Sequence[IO[bytes]],
    hashers: list[hashlib._Hash],
    *,
    take: int,
    hidden: int,
    source_half: bool,
) -> Tensor:
    src_width = 2 if source_half else 4
    size = take * hidden * src_width
    parts: list[Tensor] = []
    for handle, hasher in zip(handles, hashers, strict=True):
        data = handle.read(size)
        if len(data) != size:
            raise ValueError("five-tap raw feature file ended early")
        hasher.update(data)
        parts.append(
            torch.frombuffer(
                bytearray(data), dtype=torch.float16 if source_half else torch.float32
            ).view(take, hidden)
        )
    return torch.stack(parts, dim=1).reshape(take, -1)


def _copy_sidecars(raw_dir: Path, cell_dir: Path) -> list[Path]:
    copied: list[Path] = []
    for path in sorted(raw_dir.iterdir()):
        if not path.is_file() or path.name.startswith("layer-"):
            continue
        dest = cell_dir / path.name
        atomic_write_bytes(dest, path.read_bytes())
        copied.append(dest)
    return copied


def _publish_cell_fused_f16(
    record_id: str,
    output_root: Path,
    raw_dir: Path,
    derived: Record,
    *,
    operand: Tensor,
    fusion_sha256: str,
    geometry: GlimmerGeometry,
    chunk_rows: int,
    discard_raw: bool,
) -> tuple[Record, Record]:
    source_dtype = string(derived["feature_dtype"])
    source_half = source_dtype == "float16"
    src_width = 2 if source_half else 4
    suffix = "f16" if source_half else "f32"
    tap_paths = [raw_dir / f"layer-{t}.{suffix}" for t in geometry.gguf_taps]
    count = len(sequence(derived["input_tokens"]))
    for p in tap_paths:
        if not p.is_file() or p.stat().st_size != count * geometry.hidden_size * src_width:
            raise ValueError(f"five-tap source missing or size mismatch: {p.name}")

    cell_dir = output_root / sha256_bytes(record_id.encode("utf-8"))
    cell_dir.mkdir(parents=True, exist_ok=True)
    out_path = cell_dir / "fused.f16"
    tmp_path = cell_dir / ".tmp-fused.f16"
    handles = [p.open("rb", buffering=0) for p in tap_paths]
    hashers = [hashlib.sha256() for _ in tap_paths]
    err_sq = ref_sq = max_abs = 0.0
    try:
        with torch.no_grad(), tmp_path.open("wb") as sink:
            for start in range(0, count, chunk_rows):
                take = min(chunk_rows, count - start)
                stacked = _read_5tap_chunk(
                    handles,
                    hashers,
                    take=take,
                    hidden=geometry.hidden_size,
                    source_half=source_half,
                )
                fused = torch.nn.functional.linear(
                    stacked.to(operand.device).float(), operand
                ).cpu()
                stored = fused.half()
                if not bool(torch.isfinite(fused).all()) or not bool(torch.isfinite(stored).all()):
                    raise ValueError("nonfinite fused feature or FP16 overflow")
                diff = stored.double() - fused.double()
                err_sq += float(diff.square().sum().item())
                ref_sq += float(fused.double().square().sum().item())
                max_abs = max(max_abs, float(diff.abs().max().item()))
                sink.write(np.ascontiguousarray(stored.numpy(), dtype=np.dtype("<f2")).tobytes())
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        for h in handles:
            h.close()

    sidecars = _copy_sidecars(raw_dir, cell_dir)
    raw_refs = [
        {"path": p.name, "sha256": h.hexdigest(), "bytes": p.stat().st_size}
        for p, h in zip(tap_paths, hashers, strict=True)
    ]
    if discard_raw:
        for p in tap_paths:
            p.unlink(missing_ok=True)

    meta = derived | {
        "feature_semantics": GLIMMER_FUSED_SEMANTICS,
        "feature_dtype": "float16",
        "feature_shape": [count, geometry.hidden_size],
        "fusion_sha256": fusion_sha256,
        "fused_source": {
            "feature_dtype": source_dtype,
            "discarded_raw": discard_raw,
            "features": raw_refs,
        },
    }
    meta_path = atomic_write_bytes(cell_dir / "training-metadata.json", canonical_json(meta))
    measurement: Record = {
        "id": record_id,
        "tokens": count,
        "converted": file_ref(out_path, cell_dir),
        "relative_l2": math.sqrt(err_sq / max(ref_sq, 1e-12)),
        "max_abs": max_abs,
    }
    meas_path = atomic_write_bytes(
        cell_dir / "fusion-measurement.json", canonical_json(measurement)
    )
    files = [file_ref(out_path, output_root), file_ref(meas_path, output_root)]
    files.extend(file_ref(p, output_root) for p in sidecars)
    return {"metadata": file_ref(meta_path, output_root), "files": files}, measurement


def _publish_cell_int8(
    record_id: str,
    output_root: Path,
    raw_dir: Path,
    derived: Record,
    *,
    storage_mode: str,
    operand: Tensor | None,
    norm_gamma: np.ndarray[tuple[int], np.dtype[np.float32]] | None,
    fusion_sha256: str | None,
    ch_scale: np.ndarray[tuple[int], np.dtype[np.float32]],
    scale_summary: Record,
    geometry: GlimmerGeometry,
    chunk_rows: int,
    discard_raw: bool,
) -> tuple[Record, Record]:
    is_fused = storage_mode == "fused_int8"
    out_width = geometry.hidden_size if is_fused else geometry.concat_width
    out_name = CODEC_FILENAME if is_fused else RAW_5TAP_CODEC_FILENAME
    semantics = GLIMMER_FUSED_SEMANTICS if is_fused else GLIMMER_RAW_5TAP_SEMANTICS
    source_dtype = string(derived["feature_dtype"])
    source_half = source_dtype == "float16"
    src_width = 2 if source_half else 4
    suffix = "f16" if source_half else "f32"
    tap_paths = [raw_dir / f"layer-{t}.{suffix}" for t in geometry.gguf_taps]
    count = len(sequence(derived["input_tokens"]))
    for p in tap_paths:
        if not p.is_file() or p.stat().st_size != count * geometry.hidden_size * src_width:
            raise ValueError(f"five-tap source missing or size mismatch: {p.name}")

    cell_dir = output_root / sha256_bytes(record_id.encode("utf-8"))
    cell_dir.mkdir(parents=True, exist_ok=True)
    out_path = cell_dir / out_name
    writer = StreamingFusedInt8Writer(
        out_path,
        tokens=count,
        hidden=out_width,
        ch_scale=ch_scale,
        group_size=geometry.group_size,
        norm_gamma=norm_gamma if is_fused else None,
    )
    handles = [p.open("rb", buffering=0) for p in tap_paths]
    hashers = [hashlib.sha256() for _ in tap_paths]
    try:
        with torch.no_grad():
            for start in range(0, count, chunk_rows):
                take = min(chunk_rows, count - start)
                stacked = _read_5tap_chunk(
                    handles,
                    hashers,
                    take=take,
                    hidden=geometry.hidden_size,
                    source_half=source_half,
                )
                if is_fused:
                    assert operand is not None
                    ref_f32 = torch.nn.functional.linear(
                        stacked.to(operand.device).float(), operand
                    ).cpu()
                else:
                    ref_f32 = stacked.float()
                stored_f16 = ref_f32.half()
                if not bool(torch.isfinite(ref_f32).all()) or not bool(
                    torch.isfinite(stored_f16).all()
                ):
                    raise ValueError("nonfinite feature or FP16 overflow during INT8 streaming")
                writer.write_chunk(
                    cast(
                        "np.ndarray[tuple[int, int], np.dtype[np.float16]]",
                        np.ascontiguousarray(stored_f16.numpy(), dtype=np.dtype("<f2")),
                    ),
                    reference_f32=cast(
                        "np.ndarray[tuple[int, int], np.dtype[np.float32]]",
                        np.ascontiguousarray(ref_f32.numpy(), dtype=np.float32),
                    ),
                )
        stats = writer.finalize()
    except BaseException:
        writer.abort()
        raise
    finally:
        for h in handles:
            h.close()

    sidecars = _copy_sidecars(raw_dir, cell_dir)
    raw_refs = [
        {"path": p.name, "sha256": h.hexdigest(), "bytes": p.stat().st_size}
        for p, h in zip(tap_paths, hashers, strict=True)
    ]
    if discard_raw:
        for p in tap_paths:
            p.unlink(missing_ok=True)

    meta: Record = derived | {
        "feature_semantics": semantics,
        "feature_dtype": CODEC_DTYPE,
        "feature_shape": [count, out_width],
        "feature_codec": {
            "format": CODEC_DTYPE,
            "file": out_name,
            "group_size": geometry.group_size,
            "power": DEFAULT_POWER,
            "scale_sha256": string(scale_summary["scale_sha256"]),
            "encoded_bytes": int(stats["encoded_bytes"]),
        },
        "fused_source": {
            "feature_dtype": source_dtype,
            "discarded_raw": discard_raw,
            "features": raw_refs,
        },
    }
    if fusion_sha256 is not None:
        meta["fusion_sha256"] = fusion_sha256
    meta_path = atomic_write_bytes(cell_dir / "training-metadata.json", canonical_json(meta))
    measurement: Record = {
        "id": record_id,
        "tokens": count,
        "converted": file_ref(out_path, cell_dir),
        "raw_rel_l2": stats["raw_rel_l2"],
        "rmsnorm_rel_l2": stats["rmsnorm_rel_l2"],
        "spike_rel_l2": stats["spike_rel_l2"],
        "fusion_rel_l2": stats["fusion_rel_l2"],
        "max_abs": stats["max_abs"],
        "encoded_bytes": int(stats["encoded_bytes"]),
    }
    meas_path = atomic_write_bytes(
        cell_dir / "fusion-measurement.json", canonical_json(measurement)
    )
    files = [file_ref(out_path, output_root), file_ref(meas_path, output_root)]
    files.extend(file_ref(p, output_root) for p in sidecars)
    return {"metadata": file_ref(meta_path, output_root), "files": files}, measurement


def _publish_cell_raw_5tap_f16(
    record_id: str,
    output_root: Path,
    raw_dir: Path,
    derived: Record,
    *,
    geometry: GlimmerGeometry,
) -> tuple[Record, Record]:
    source_dtype = string(derived["feature_dtype"])
    suffix = "f16" if source_dtype == "float16" else "f32"
    count = len(sequence(derived["input_tokens"]))
    src_width = 2 if source_dtype == "float16" else 4
    cell_dir = output_root / sha256_bytes(record_id.encode("utf-8"))
    cell_dir.mkdir(parents=True, exist_ok=True)
    files: list[Record] = []
    total_bytes = 0
    for tap in geometry.gguf_taps:
        src = raw_dir / f"layer-{tap}.{suffix}"
        if not src.is_file() or src.stat().st_size != count * geometry.hidden_size * src_width:
            raise ValueError(f"five-tap raw file missing or size mismatch: {src.name}")
        dest = cell_dir / src.name
        atomic_write_bytes(dest, src.read_bytes())
        total_bytes += dest.stat().st_size
        files.append(file_ref(dest, output_root))
    sidecars = _copy_sidecars(raw_dir, cell_dir)
    files.extend(file_ref(p, output_root) for p in sidecars)
    meta_path = atomic_write_bytes(cell_dir / "training-metadata.json", canonical_json(derived))
    measurement: Record = {
        "id": record_id,
        "tokens": count,
        "total_bytes": total_bytes,
    }
    return {"metadata": file_ref(meta_path, output_root), "files": files}, measurement


def _compress_bootstrap_f16_cell(
    record_id: str,
    output_root: Path,
    boot_dir: Path,
    boot_row: Record,
    *,
    storage_mode: str,
    ch_scale: np.ndarray[tuple[int], np.dtype[np.float32]],
    scale_summary: Record,
    norm_gamma: np.ndarray[tuple[int], np.dtype[np.float32]] | None,
    geometry: GlimmerGeometry,
    chunk_rows: int,
) -> tuple[Record, Record]:
    is_fused = storage_mode == "fused_int8"
    out_width = geometry.hidden_size if is_fused else geometry.concat_width
    out_name = CODEC_FILENAME if is_fused else RAW_5TAP_CODEC_FILENAME
    semantics = GLIMMER_FUSED_SEMANTICS if is_fused else GLIMMER_RAW_5TAP_SEMANTICS

    boot_meta_path = resolve_ref(boot_row["metadata"], boot_dir, verify=True)
    boot_meta = read_json(boot_meta_path)
    boot_cell_dir = boot_meta_path.parent
    count = len(sequence(boot_meta["input_tokens"]))

    cell_dir = output_root / sha256_bytes(record_id.encode("utf-8"))
    cell_dir.mkdir(parents=True, exist_ok=True)
    out_path = cell_dir / out_name
    writer = StreamingFusedInt8Writer(
        out_path,
        tokens=count,
        hidden=out_width,
        ch_scale=ch_scale,
        group_size=geometry.group_size,
        norm_gamma=norm_gamma if is_fused else None,
    )
    try:
        if is_fused:
            f16_path = boot_cell_dir / "fused.f16"
            mm = np.memmap(f16_path, dtype=np.dtype("<f2"), mode="r", shape=(count, out_width))
            try:
                for start in range(0, count, chunk_rows):
                    end = min(count, start + chunk_rows)
                    writer.write_chunk(
                        cast(
                            "np.ndarray[tuple[int, int], np.dtype[np.float16]]",
                            np.ascontiguousarray(mm[start:end], dtype=np.dtype("<f2")),
                        )
                    )
            finally:
                del mm
        else:
            suffix = "f16" if boot_meta["feature_dtype"] == "float16" else "f32"
            src_half = suffix == "f16"
            tap_paths = [boot_cell_dir / f"layer-{t}.{suffix}" for t in geometry.gguf_taps]
            handles = [p.open("rb", buffering=0) for p in tap_paths]
            hashers = [hashlib.sha256() for _ in tap_paths]
            try:
                for start in range(0, count, chunk_rows):
                    take = min(chunk_rows, count - start)
                    stacked = _read_5tap_chunk(
                        handles,
                        hashers,
                        take=take,
                        hidden=geometry.hidden_size,
                        source_half=src_half,
                    )
                    writer.write_chunk(
                        cast(
                            "np.ndarray[tuple[int, int], np.dtype[np.float16]]",
                            np.ascontiguousarray(stacked.half().numpy(), dtype=np.dtype("<f2")),
                        )
                    )
            finally:
                for h in handles:
                    h.close()
        stats = writer.finalize()
    except BaseException:
        writer.abort()
        raise

    sidecars: list[Path] = []
    for p in sorted(boot_cell_dir.iterdir()):
        if (
            not p.is_file()
            or p.name.startswith("layer-")
            or p.name in {"fused.f16", "training-metadata.json", "fusion-measurement.json"}
        ):
            continue
        dest = cell_dir / p.name
        atomic_write_bytes(dest, p.read_bytes())
        sidecars.append(dest)

    new_meta = boot_meta | {
        "feature_semantics": semantics,
        "feature_dtype": CODEC_DTYPE,
        "feature_shape": [count, out_width],
        "feature_codec": {
            "format": CODEC_DTYPE,
            "file": out_name,
            "group_size": geometry.group_size,
            "power": DEFAULT_POWER,
            "scale_sha256": string(scale_summary["scale_sha256"]),
            "encoded_bytes": int(stats["encoded_bytes"]),
        },
    }
    meta_path = atomic_write_bytes(cell_dir / "training-metadata.json", canonical_json(new_meta))
    measurement: Record = {
        "id": record_id,
        "tokens": count,
        "converted": file_ref(out_path, cell_dir),
        "raw_rel_l2": stats["raw_rel_l2"],
        "rmsnorm_rel_l2": stats["rmsnorm_rel_l2"],
        "spike_rel_l2": stats["spike_rel_l2"],
        "fusion_rel_l2": stats["fusion_rel_l2"],
        "max_abs": stats["max_abs"],
        "encoded_bytes": int(stats["encoded_bytes"]),
    }
    meas_path = atomic_write_bytes(
        cell_dir / "fusion-measurement.json", canonical_json(measurement)
    )
    files = [file_ref(out_path, output_root), file_ref(meas_path, output_root)]
    files.extend(file_ref(p, output_root) for p in sidecars)
    return {"metadata": file_ref(meta_path, output_root), "files": files}, measurement


def _cleanup_orphan_scratch(
    output_dir: Path,
    selected: tuple[str, ...],
    committed_ids: set[str],
    *,
    discard_raw: bool,
    boot_dir: Path | None = None,
    boot_ids: tuple[str, ...] = (),
    boot_committed_ids: set[str],
) -> None:
    for entry in list(output_dir.glob(".tmp-*")):
        if entry.is_file() and not entry.is_symlink():
            entry.unlink(missing_ok=True)
    if discard_raw:
        for attempt_dir in sorted(output_dir.glob("attempt-*")):
            if attempt_dir.is_dir() and not attempt_dir.is_symlink():
                for child in sorted(attempt_dir.iterdir()):
                    if child.name in selected and child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child)
    for key in selected:
        if key in committed_ids:
            continue
        orphan = output_dir / sha256_bytes(key.encode("utf-8"))
        if orphan.is_dir() and not orphan.is_symlink():
            shutil.rmtree(orphan)
    if boot_dir is not None and boot_dir.is_dir():
        for key in boot_ids:
            if key in boot_committed_ids:
                continue
            orphan = boot_dir / sha256_bytes(key.encode("utf-8"))
            if orphan.is_dir() and not orphan.is_symlink():
                shutil.rmtree(orphan)


def _next_attempt(root: Path) -> Path:
    idx = 0
    while (root / f"attempt-{idx}").exists():
        idx += 1
    attempt = root / f"attempt-{idx}"
    attempt.mkdir(parents=True, exist_ok=False)
    return attempt


def replay_glimmer_pilot(
    specification: Path,
    output_dir: Path,
    *,
    storage_mode: str = "fused_int8",
    fc_path: Path | None = None,
    scale_file: Path | None = None,
    bootstrap_records: int = DEFAULT_BOOTSTRAP_RECORDS,
    bootstrap_bytes: int = DEFAULT_BOOTSTRAP_BYTES,
    fit_stride: int = 4,
    chunk_rows: int = 1024,
    device: str = "cpu",
    discard_raw: bool = True,
    stop_after_records: int | None = None,
) -> Record:
    """Run Glimmer five-tap capture, token replay, and INT8/FP16 storage with crash-safe resume."""
    began = now()
    if storage_mode not in STORAGE_MODES:
        raise ValueError(
            f"unsupported storage_mode {storage_mode!r}; expected one of {sorted(STORAGE_MODES)}"
        )
    if not 1 <= chunk_rows <= 8192 or device not in ("cpu", "cuda"):
        raise ValueError("invalid chunk_rows or device")
    if fit_stride < 1 or bootstrap_records < 1 or bootstrap_bytes < 1:
        raise ValueError("fit_stride, bootstrap_records, and bootstrap_bytes must be positive")

    raw = read_json(specification)
    if (
        not REPLAY_FIELDS <= set(raw) <= REPLAY_FIELDS | REPLAY_OPTIONAL
        or raw.get("schema") != REPLAY_SCHEMA
    ):
        raise ValueError("unsupported Glimmer replay specification")

    root = specification.resolve().parent
    binary = resolve_ref(raw["binary"], root, verify=True)
    target = resolve_ref(raw["target"], root, verify=True)
    target_precision = string(raw["target_precision"])
    allow_synthetic = boolean(raw.get("allow_synthetic_target", False))
    target_sha = validate_non_iq3_target(
        target_path=target,
        target_precision=target_precision,
        allow_synthetic=allow_synthetic,
    )
    geometry = _geometry_from_spec(raw)
    selected = tuple(string(v) for v in sequence(raw["ids"]))
    raw_dtype = string(raw["feature_dtype"])
    context = integer(raw["context"])
    chunk = integer(raw["chunk"])
    limit = integer(raw["capture_limit_bytes"])
    soft = integer(raw.get("soft_targets", 0))
    strict_greedy = boolean(raw.get("strict_greedy", True))
    if (
        raw_dtype not in {"float16", "float32"}
        or not 128 <= context <= 32768
        or not 1 <= chunk <= 512
    ):
        raise ValueError("invalid replay raw_dtype, context, or chunk")

    shard_paths = tuple(resolve_ref(v, root, verify=True) for v in sequence(raw["streams"]))
    streams, protected = locate_glimmer_streams(
        shard_paths, selected, expected_target_sha256=target_sha
    )
    if any(len(item.tokens) > context for item in streams.values()):
        raise ValueError("token stream exceeds replay context; truncation is prohibited")

    needs_fc = storage_mode in {"fused_int8", "fused_f16"}
    operand: Tensor | None = None
    norm_gamma: np.ndarray[tuple[int], np.dtype[np.float32]] | None = None
    fusion_sha256: str | None = None
    fusion_desc: Record | None = None
    if needs_fc:
        if fc_path is None:
            raise ValueError(
                f"storage_mode={storage_mode!r} requires fc_path (assistant GGUF or .pt/.npz)"
            )
        fc_t, gamma_t, fusion_sha256 = load_fc_weight_file(
            fc_path, expected_hidden=geometry.hidden_size, expected_taps=geometry.gguf_taps
        )
        operand = fc_t.to(device).float()
        norm_gamma = None if gamma_t is None else gamma_t.numpy().astype(np.float32)
        fusion_desc = {
            "sha256": fusion_sha256,
            "shape": list(operand.shape),
            "gguf_taps": list(geometry.gguf_taps),
            "hf_target_layer_ids": list(geometry.hf_taps),
            "source_file": file_ref(fc_path.resolve(), output_dir),
        }

    is_int8 = storage_mode in {"fused_int8", "raw_5tap_int8"}
    out_width = (
        geometry.hidden_size
        if storage_mode in {"fused_int8", "fused_f16"}
        else geometry.concat_width
    )
    out_filename = CODEC_FILENAME if storage_mode == "fused_int8" else RAW_5TAP_CODEC_FILENAME

    # Budget check before launching capture.
    raw_width = 2 if raw_dtype == "float16" else 4
    raw_sizes = {k: len(streams[k].tokens) * geometry.concat_width * raw_width for k in selected}
    max_raw = max(raw_sizes.values(), default=0)
    if is_int8:
        out_sizes = {
            k: encoded_byte_size(len(streams[k].tokens), out_width, geometry.group_size)
            for k in selected
        }
    elif storage_mode == "fused_f16":
        out_sizes = {k: len(streams[k].tokens) * geometry.hidden_size * 2 for k in selected}
    else:
        out_sizes = dict(raw_sizes)
    total_out = sum(out_sizes.values())
    forecast = total_out + (max_raw if discard_raw else sum(raw_sizes.values()))
    if forecast > limit:
        raise ValueError(
            f"replay payload forecast ({forecast} B) exceeds capture_limit_bytes ({limit} B)"
        )

    ch_scale: np.ndarray[tuple[int], np.dtype[np.float32]] | None = None
    scale_summary: Record | None = None
    scale_mode = "none"
    bootstrap_ids: tuple[str, ...] = ()
    if is_int8:
        if scale_file is not None:
            scale_mode = "scale_file"
            ch_scale, scale_summary = load_channel_scales(
                scale_file,
                hidden=out_width,
                group_size=geometry.group_size,
                verify=True,
                expected_target_sha256=target_sha,
                expected_fusion_sha256=fusion_sha256,
            )
        else:
            scale_mode = "bootstrap"
            chosen_boot: list[str] = []
            acc_bytes = 0
            for key in selected:
                rec_f16_bytes = len(streams[key].tokens) * out_width * 2
                if chosen_boot and (
                    len(chosen_boot) >= bootstrap_records
                    or acc_bytes + rec_f16_bytes > bootstrap_bytes
                ):
                    break
                chosen_boot.append(key)
                acc_bytes += rec_f16_bytes
            bootstrap_ids = tuple(chosen_boot)

    expected_state: Record = {
        "schema": "glimmer-replay-state-v1",
        "storage_mode": storage_mode,
        "target_sha256": target_sha,
        "target_precision": target_precision,
        "fusion_sha256": fusion_sha256,
        "geometry": geometry.to_record(),
        "discard_raw": discard_raw,
        "scale_mode": scale_mode,
        "scale_sha256": string(scale_summary["scale_sha256"])
        if scale_summary is not None
        else None,
        "fit_stride": fit_stride,
        "bootstrap_ids": list(bootstrap_ids),
    }

    if output_dir.is_symlink():
        raise ValueError("linked Glimmer replay directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    spec_path = output_dir / "specification.json"
    state_path = output_dir / "replay-state.json"
    scale_json_path = output_dir / "codec-scale.json"
    progress_path = output_dir / "progress.json"

    if spec_path.exists():
        if canonical_identity(read_json(spec_path)) != canonical_identity(raw):
            raise ValueError("cannot resume Glimmer replay with a changed specification")
        if not state_path.exists() or canonical_identity(
            read_json(state_path)
        ) != canonical_identity(expected_state):
            raise ValueError("cannot resume Glimmer replay with changed storage/scale state")
    else:
        if any(output_dir.iterdir()):
            raise ValueError("unbound nonempty Glimmer replay directory")
        atomic_write_bytes(state_path, canonical_json(expected_state))
        atomic_write_bytes(spec_path, canonical_json(raw))

    if is_int8:
        if scale_mode == "scale_file":
            assert ch_scale is not None and scale_summary is not None
            if not scale_json_path.exists():
                write_codec_scale_files(output_dir, ch_scale, scale_summary)
        elif scale_json_path.exists():
            ch_scale, scale_summary = load_channel_scales(
                scale_json_path,
                hidden=out_width,
                group_size=geometry.group_size,
                verify=True,
                expected_target_sha256=target_sha,
                expected_fusion_sha256=fusion_sha256,
            )

    prior: list[Record] = []
    if progress_path.exists():
        prior = [record(v) for v in sequence(read_json(progress_path)["records"])]
        if tuple(string(r["id"]) for r in prior) != selected[: len(prior)]:
            raise ValueError("replay progress.json IDs disagree with specification")
        if is_int8 and prior and scale_summary is None:
            raise ValueError("committed INT8 progress exists without sealed codec-scale.json")
        for row in prior:
            resolve_ref(row["metadata"], output_dir, verify=True)
            for fref in sequence(row["files"]):
                resolve_ref(fref, output_dir, verify=True)

    committed_ids = {string(r["id"]) for r in prior}
    boot_dir = output_dir / "scratch" / "bootstrap"
    boot_prior: list[Record] = []
    boot_committed_ids: set[str] = set()
    if (
        scale_mode == "bootstrap"
        and scale_summary is None
        and (boot_dir / "progress.json").exists()
    ):
        boot_prior = [record(v) for v in sequence(read_json(boot_dir / "progress.json")["records"])]
        if tuple(string(r["id"]) for r in boot_prior) != bootstrap_ids[: len(boot_prior)]:
            raise ValueError("bootstrap progress.json disagrees with bootstrap_ids")
        for brow in boot_prior:
            resolve_ref(brow["metadata"], boot_dir, verify=True)
            for fref in sequence(brow["files"]):
                resolve_ref(fref, boot_dir, verify=True)
        boot_committed_ids = {string(r["id"]) for r in boot_prior}

    _cleanup_orphan_scratch(
        output_dir,
        selected,
        committed_ids,
        discard_raw=discard_raw,
        boot_dir=boot_dir if scale_mode == "bootstrap" else None,
        boot_ids=bootstrap_ids,
        boot_committed_ids=boot_committed_ids,
    )

    progress = CaptureProgress(output_dir, prior)
    boot_pending = (
        [k for k in bootstrap_ids if k not in boot_committed_ids]
        if (scale_mode == "bootstrap" and scale_summary is None)
        else []
    )
    stream_pending = [k for k in selected if k not in committed_ids]

    def _seal_bootstrap(
        boot_rows: list[Record],
    ) -> tuple[np.ndarray[tuple[int], np.dtype[np.float32]], Record]:
        acc = ChannelScaleAccumulator(
            hidden=out_width, stride=fit_stride, group_size=geometry.group_size
        )
        for brow in boot_rows:
            bmeta_path = resolve_ref(brow["metadata"], boot_dir, verify=True)
            bmeta = read_json(bmeta_path)
            bcell = bmeta_path.parent
            n_tok = len(sequence(bmeta["input_tokens"]))
            if storage_mode == "fused_int8":
                acc.add_f16_file(bcell / "fused.f16", n_tok)
            else:
                suffix = "f16" if bmeta["feature_dtype"] == "float16" else "f32"
                src_half = suffix == "f16"
                tap_paths = [bcell / f"layer-{t}.{suffix}" for t in geometry.gguf_taps]
                handles = [p.open("rb", buffering=0) for p in tap_paths]
                hashers = [hashlib.sha256() for _ in tap_paths]
                acc.begin_record()
                try:
                    for start in range(0, n_tok, chunk_rows):
                        take = min(chunk_rows, n_tok - start)
                        stacked = _read_5tap_chunk(
                            handles,
                            hashers,
                            take=take,
                            hidden=geometry.hidden_size,
                            source_half=src_half,
                        )
                        acc.update_chunk(
                            cast(
                                "np.ndarray[tuple[int, int], np.dtype[np.float16]]",
                                np.ascontiguousarray(stacked.half().numpy(), dtype=np.dtype("<f2")),
                            ),
                            context=str(bcell),
                        )
                finally:
                    for h in handles:
                        h.close()
                acc.end_record()
        fit_digest = canonical_identity(
            {"bootstrap_ids": list(bootstrap_ids), "spec": canonical_identity(raw)}
        )
        fitted, summary = acc.finalize(
            fit_corpus_sha256=fit_digest,
            target_sha256=target_sha,
            fusion_sha256=fusion_sha256,
            scale_origin="glimmer_bootstrap_train_only",
        )
        write_codec_scale_files(output_dir, fitted, summary)
        return fitted, summary

    processed_this_session = 0

    def _drain_bootstrap(
        boot_rows: list[Record],
        fitted: np.ndarray[tuple[int], np.dtype[np.float32]],
        summary: Record,
    ) -> None:
        nonlocal processed_this_session
        for brow in boot_rows:
            key = string(brow["id"])
            if key in committed_ids:
                continue
            cell, _meas = _compress_bootstrap_f16_cell(
                key,
                output_dir,
                boot_dir,
                brow,
                storage_mode=storage_mode,
                ch_scale=fitted,
                scale_summary=summary,
                norm_gamma=norm_gamma,
                geometry=geometry,
                chunk_rows=chunk_rows,
            )
            item = streams[key]
            row_base = {k: v for k, v in item.row.items() if k not in {"metadata", "files"}}
            progress.append(row_base | cell)
            committed_ids.add(key)
            processed_this_session += 1
            if stop_after_records is not None and processed_this_session >= stop_after_records:
                raise InterruptedError(
                    f"simulated interruption after {processed_this_session} record(s)"
                )
        if boot_dir.exists():
            shutil.rmtree(boot_dir)

    attempt: Path | None = None
    try:
        # If bootstrap finished capturing before a crash but wasn't drained yet, seal & drain now.
        if scale_mode == "bootstrap" and scale_summary is None and not boot_pending and boot_prior:
            ch_scale, scale_summary = _seal_bootstrap(boot_prior)
            _drain_bootstrap(boot_prior, ch_scale, scale_summary)
            stream_pending = [k for k in selected if k not in committed_ids]

        if boot_pending or stream_pending:
            attempt = _next_attempt(output_dir)
            cmd_prefix = [string(v) for v in sequence(raw.get("command_prefix", []))]
            command = [*cmd_prefix, str(binary)]
            if binary == Path(__file__).resolve().with_name("synthetic.py"):
                if not allow_synthetic or target_precision != "synthetic-nvfp4":
                    raise ValueError("synthetic capture requires a synthetic target")
                command = [sys.executable, "-B", "-m", "bitdraft.glimmer.data.synthetic"]
            argv = [*command, str(target), str(context), "replay"]
            write_json(attempt / "command.json", {"argv": argv, "pending": len(stream_pending)})
            cap_device = string(raw.get("device", device))
            consistent = 32 if boolean(raw.get("decode_consistent", True)) else 0
            with _glimmer_capture_process(
                argv,
                binary.parent,
                attempt / "replay.log",
                device=cap_device,
                consistent=consistent,
            ) as (stdin, replies):

                def replay_one(key: str) -> tuple[Path, Record]:
                    assert attempt is not None
                    item = streams[key]
                    dest = attempt / key
                    req: Record = {
                        "tokens": list(item.tokens),
                        "output_cap": 0,
                        "output": str(dest),
                        "feature_dtype": raw_dtype,
                        "spans": [list(span) for span in item.spans],
                        "replay": {"chunk": chunk, **({"soft": soft} if soft else {})},
                        "taps": list(geometry.gguf_taps),
                        "hidden_size": geometry.hidden_size,
                    }
                    stdin.write(canonical_json(req))
                    stdin.flush()
                    resp = replies.receive(1800)
                    if resp.get("status") != "complete" or resp.get("output") != str(dest):
                        raise ValueError(f"native capture response mismatch for {key}: {resp}")
                    derived = _checked_glimmer_capture_metadata(
                        item,
                        read_json(dest / "capture.json"),
                        raw_dtype=raw_dtype,
                        chunk=chunk,
                        target_sha256=target_sha,
                        target_precision=target_precision,
                        raw_capture_ref=file_ref(dest / "capture.json", dest),
                        geometry=geometry,
                        soft=soft,
                        directory=dest,
                        strict_greedy=strict_greedy,
                    )
                    if item.source is not None:
                        atomic_write_bytes(dest / "source.json", canonical_json(item.source))
                    # Always preserve token-stream.json so re-replay works if taps or projection change.
                    atomic_write_bytes(
                        dest / "token-stream.json",
                        canonical_json(
                            token_stream(
                                key,
                                item.tokens,
                                item.spans,
                                item.prompt_tokens,
                                target_sha,
                                item.source,
                                {
                                    "route": "token-replay-v1",
                                    "chunk": chunk,
                                    "source_metadata": file_ref(item.metadata, dest),
                                },
                            )
                        ),
                    )
                    return dest, derived

                if boot_pending:
                    boot_dir.mkdir(parents=True, exist_ok=True)
                    boot_progress = CaptureProgress(boot_dir, boot_prior)
                    try:
                        for key in boot_pending:
                            dest, derived = replay_one(key)
                            if storage_mode == "fused_int8":
                                assert operand is not None and fusion_sha256 is not None
                                bcell, _ = _publish_cell_fused_f16(
                                    key,
                                    boot_dir,
                                    dest,
                                    derived,
                                    operand=operand,
                                    fusion_sha256=fusion_sha256,
                                    geometry=geometry,
                                    chunk_rows=chunk_rows,
                                    discard_raw=discard_raw,
                                )
                            else:
                                bcell, _ = _publish_cell_raw_5tap_f16(
                                    key, boot_dir, dest, derived, geometry=geometry
                                )
                            item = streams[key]
                            row_base = {
                                k: v for k, v in item.row.items() if k not in {"metadata", "files"}
                            }
                            boot_progress.append(row_base | bcell)
                            boot_committed_ids.add(key)
                            if discard_raw and dest.is_dir():
                                shutil.rmtree(dest)
                        sealed_rows = list(boot_progress.records)
                    finally:
                        boot_progress.close()
                    ch_scale, scale_summary = _seal_bootstrap(sealed_rows)
                    _drain_bootstrap(sealed_rows, ch_scale, scale_summary)
                    stream_pending = [k for k in selected if k not in committed_ids]

                for key in stream_pending:
                    dest, derived = replay_one(key)
                    if is_int8:
                        assert ch_scale is not None and scale_summary is not None
                        cell, _ = _publish_cell_int8(
                            key,
                            output_dir,
                            dest,
                            derived,
                            storage_mode=storage_mode,
                            operand=operand,
                            norm_gamma=norm_gamma,
                            fusion_sha256=fusion_sha256,
                            ch_scale=ch_scale,
                            scale_summary=scale_summary,
                            geometry=geometry,
                            chunk_rows=chunk_rows,
                            discard_raw=discard_raw,
                        )
                    elif storage_mode == "fused_f16":
                        assert operand is not None and fusion_sha256 is not None
                        cell, _ = _publish_cell_fused_f16(
                            key,
                            output_dir,
                            dest,
                            derived,
                            operand=operand,
                            fusion_sha256=fusion_sha256,
                            geometry=geometry,
                            chunk_rows=chunk_rows,
                            discard_raw=discard_raw,
                        )
                    else:
                        cell, _ = _publish_cell_raw_5tap_f16(
                            key, output_dir, dest, derived, geometry=geometry
                        )
                    item = streams[key]
                    row_base = {k: v for k, v in item.row.items() if k not in {"metadata", "files"}}
                    progress.append(row_base | cell)
                    committed_ids.add(key)
                    if discard_raw and dest.is_dir():
                        shutil.rmtree(dest)
                    processed_this_session += 1
                    if (
                        stop_after_records is not None
                        and processed_this_session >= stop_after_records
                    ):
                        raise InterruptedError(
                            f"simulated interruption after {processed_this_session} record(s)"
                        )
        progress.close()

        # Remove disposable scratch folder once everything is committed.
        scratch_dir = output_dir / "scratch"
        if scratch_dir.is_dir() and not any(scratch_dir.iterdir()):
            scratch_dir.rmdir()

        corpus_schema = (
            "fused-corpus-v1"
            if storage_mode in {"fused_int8", "fused_f16"}
            else "glimmer-5tap-corpus-v1"
        )
        manifest: Record = {
            "schema": corpus_schema,
            "glimmer_replay_schema": REPLAY_SCHEMA,
            "storage_mode": storage_mode,
            "target_sha256": target_sha,
            "target_precision": target_precision,
            "geometry": geometry.to_record(),
            "protected": sorted(protected),
            "expected_train": len(progress.records),
            "records": progress.records,
        }
        if fusion_desc is not None:
            manifest["fusion"] = fusion_desc
        if is_int8:
            assert scale_summary is not None
            manifest["feature_codec"] = codec_manifest_block(
                output_dir,
                output_dir / "codec-scale.f32",
                string(scale_summary["scale_sha256"]),
                string(scale_summary["fit_corpus_sha256"]),
                filename=out_filename,
                group_size=geometry.group_size,
            )

        # Compute supervision & writer agreement summary across all committed records.
        win_full15 = win_min3 = greedy_diff = greedy_trans = 0
        for row in progress.records:
            meta = read_json(resolve_ref(row["metadata"], output_dir, verify=False))
            wins = capture_supervision(string(row["id"]), meta, min_labels=3)
            win_min3 += len(wins)
            win_full15 += sum(len(w.labels) == 15 for w in wins)
            tr = record(meta.get("token_replay", {}))
            if "writer" in tr and number(record(tr["writer"]).get("temperature", 0.0)) == 0.0:
                greedy_diff += integer(tr.get("differing_tokens", 0))
                greedy_trans += len(sequence(meta["input_tokens"])) - integer(meta["prompt_tokens"])

        atomic_write_bytes(output_dir / "corpus.json", canonical_json(manifest))
        result: Record = {
            "status": "complete",
            "route": f"glimmer-replay-{storage_mode}",
            "storage_mode": storage_mode,
            "records": len(progress.records),
            "target_sha256": target_sha,
            "target_precision": target_precision,
            "gguf_taps": list(geometry.gguf_taps),
            "hf_target_layer_ids": list(geometry.hf_taps),
            "windows_full15": win_full15,
            "windows_min3": win_min3,
            "greedy_transitions": greedy_trans,
            "greedy_differing_tokens": greedy_diff,
            "elapsed_seconds": round(now() - began, 4),
            "corpus": file_ref(output_dir / "corpus.json"),
        }
        if is_int8 and scale_summary is not None:
            result["scale_sha256"] = string(scale_summary["scale_sha256"])
        write_json(
            output_dir / "result.json",
            result | {"corpus": rebase_ref(result["corpus"], output_dir)},
        )
        return result
    except BaseException as err:
        if attempt is not None:
            write_json(
                attempt / "failure.json",
                {"error": str(err), "completed": len(progress.records)},
            )
        progress.close()
        raise


def verify_glimmer_corpus(corpus_dir: Path) -> Record:
    """Full offline integrity audit for any Glimmer replay corpus directory."""
    root = corpus_dir.resolve()
    manifest = read_json(root / "corpus.json")
    storage_mode = string(manifest["storage_mode"])
    precision = string(manifest["target_precision"])
    target_sha = validate_non_iq3_target(
        target_sha256=string(manifest["target_sha256"]),
        target_precision=precision,
        allow_synthetic=(precision == "synthetic-nvfp4"),
    )
    geom_raw = record(manifest["geometry"])
    geometry = GlimmerGeometry(
        num_layers=integer(geom_raw["num_layers"]),
        hidden_size=integer(geom_raw["hidden_size"]),
        vocab_size=integer(geom_raw["vocab_size"]),
        hf_taps=tuple(integer(v) for v in sequence(geom_raw["hf_target_layer_ids"])),
        gguf_taps=tuple(integer(v) for v in sequence(geom_raw["gguf_taps"])),
        group_size=integer(geom_raw["group_size"]),
    )
    validate_glimmer_taps(
        geometry.gguf_taps, expected=GLIMMER_GGUF_TAPS, hf_forbidden=GLIMMER_HF_TARGET_LAYER_IDS
    )
    protected = {string(v).strip() for v in sequence(manifest["protected"])}
    if "heldout24" not in protected:
        raise ValueError("corpus protected set missing heldout24")

    is_int8 = storage_mode in {"fused_int8", "raw_5tap_int8"}
    out_width = (
        geometry.hidden_size
        if storage_mode in {"fused_int8", "fused_f16"}
        else geometry.concat_width
    )
    scale_sha: str | None = None
    if is_int8:
        codec_block = record(manifest["feature_codec"])
        scale_sha = string(codec_block["scale_sha256"])
        _, loaded_summary = load_channel_scales(
            root / "codec-scale.json",
            hidden=out_width,
            group_size=geometry.group_size,
            verify=True,
            expected_target_sha256=target_sha,
        )
        if string(loaded_summary["scale_sha256"]) != scale_sha:
            raise ValueError("corpus codec scale_sha256 disagrees with codec-scale.json")

    records_list = [record(r) for r in sequence(manifest["records"])]
    if len(records_list) != integer(manifest["expected_train"]):
        raise ValueError("corpus record count disagrees with expected_train")

    total_tokens = 0
    total_feature_bytes = 0
    total_windows_min3 = 0
    seen_ids: set[str] = set()
    for row in records_list:
        rid = string(row["id"])
        if rid in seen_ids or has_heldout_record_identity(row) or (record_names(row) & protected):
            raise ValueError(f"duplicate or protected record in corpus: {rid}")
        seen_ids.add(rid)
        meta_path = resolve_ref(row["metadata"], root, verify=True)
        meta = read_json(meta_path)
        validate_glimmer_taps(
            meta["taps"], expected=geometry.gguf_taps, hf_forbidden=geometry.hf_taps
        )
        n_tok = len(sequence(meta["input_tokens"]))
        total_tokens += n_tok
        total_windows_min3 += len(capture_supervision(rid, meta, min_labels=3))

        files_by_name = {
            (p := resolve_ref(fref, root, verify=True)).name: p for fref in sequence(row["files"])
        }
        if "token-stream.json" not in files_by_name:
            raise ValueError(f"record {rid} missing preserved token-stream.json")
        ts = read_json(files_by_name["token-stream.json"])
        if sequence(ts["tokens"]) != sequence(meta["input_tokens"]):
            raise ValueError(f"record {rid} token-stream.json disagrees with metadata tokens")

        if is_int8:
            fname = CODEC_FILENAME if storage_mode == "fused_int8" else RAW_5TAP_CODEC_FILENAME
            fpath = files_by_name[fname]
            decoded = decode_fused_int8_g128(
                fpath.read_bytes(),
                expected_tokens=n_tok,
                expected_hidden=out_width,
                expected_group_size=geometry.group_size,
                expected_scale_sha256=scale_sha,
            )
            if not bool(torch.isfinite(decoded).all()):
                raise ValueError(f"nonfinite decoded INT8 feature for {rid}")
            total_feature_bytes += fpath.stat().st_size
        elif storage_mode == "fused_f16":
            fpath = files_by_name["fused.f16"]
            if fpath.stat().st_size != n_tok * out_width * 2:
                raise ValueError(f"fused.f16 byte length mismatch for {rid}")
            total_feature_bytes += fpath.stat().st_size
        else:
            suffix = "f16" if meta["feature_dtype"] == "float16" else "f32"
            w = 2 if suffix == "f16" else 4
            for tap in geometry.gguf_taps:
                fpath = files_by_name[f"layer-{tap}.{suffix}"]
                if fpath.stat().st_size != n_tok * geometry.hidden_size * w:
                    raise ValueError(f"raw tap {fpath.name} size mismatch for {rid}")
                total_feature_bytes += fpath.stat().st_size

    return {
        "status": "verified",
        "storage_mode": storage_mode,
        "records": len(records_list),
        "total_tokens": total_tokens,
        "feature_bytes": total_feature_bytes,
        "windows_min3": total_windows_min3,
        "gguf_taps": list(geometry.gguf_taps),
        "scale_sha256": scale_sha,
    }


def _load_record_matrix(
    row: Record,
    root: Path,
    *,
    storage_mode: str,
    geometry: GlimmerGeometry,
    operand: Tensor | None = None,
) -> np.ndarray[tuple[int, int], np.dtype[np.float16]]:
    meta = read_json(resolve_ref(row["metadata"], root, verify=True))
    n_tok = len(sequence(meta["input_tokens"]))
    files = {(p := resolve_ref(f, root, verify=True)).name: p for f in sequence(row["files"])}
    if storage_mode == "fused_f16":
        return (
            np.frombuffer(files["fused.f16"].read_bytes(), dtype=np.dtype("<f2"))
            .reshape(n_tok, geometry.hidden_size)
            .copy()
        )
    if storage_mode in {"fused_int8", "raw_5tap_int8"}:
        fname = CODEC_FILENAME if storage_mode == "fused_int8" else RAW_5TAP_CODEC_FILENAME
        width = geometry.hidden_size if storage_mode == "fused_int8" else geometry.concat_width
        dec = decode_fused_int8_g128(
            files[fname].read_bytes(),
            expected_tokens=n_tok,
            expected_hidden=width,
            expected_group_size=geometry.group_size,
        )
        return cast(
            "np.ndarray[tuple[int, int], np.dtype[np.float16]]",
            np.ascontiguousarray(dec.numpy(), dtype=np.dtype("<f2")),
        )
    suffix = "f16" if meta["feature_dtype"] == "float16" else "f32"
    dt = np.dtype("<f2") if suffix == "f16" else np.dtype("<f4")
    parts = [
        np.frombuffer(files[f"layer-{t}.{suffix}"].read_bytes(), dtype=dt).reshape(
            n_tok, geometry.hidden_size
        )
        for t in geometry.gguf_taps
    ]
    concat = np.concatenate(parts, axis=1)
    if operand is not None:
        with torch.no_grad():
            fused = torch.nn.functional.linear(
                torch.from_numpy(concat.astype(np.float32)), operand.cpu().float()
            ).half()
        return cast(
            "np.ndarray[tuple[int, int], np.dtype[np.float16]]",
            np.ascontiguousarray(fused.numpy(), dtype=np.dtype("<f2")),
        )
    return cast(
        "np.ndarray[tuple[int, int], np.dtype[np.float16]]",
        np.ascontiguousarray(concat.astype(np.float16), dtype=np.dtype("<f2")),
    )


def compare_glimmer_captures(
    reference_dir: Path,
    candidate_dir: Path,
    *,
    fc_path: Path | None = None,
) -> Record:
    """Compare reference vs streamed/INT8 captures on matched non-IQ3 inputs.

    Verifies 100% token/span/greedy/supervision parity and measures feature relative L2
    (raw, RMSNorm-weighted, spike-channel) plus exact byte compression ratio.
    """
    ref_root = reference_dir.resolve()
    cand_root = candidate_dir.resolve()
    ref_manifest = read_json(ref_root / "corpus.json")
    cand_manifest = read_json(cand_root / "corpus.json")

    ref_mode = string(ref_manifest["storage_mode"])
    cand_mode = string(cand_manifest["storage_mode"])
    if ref_manifest["target_sha256"] != cand_manifest["target_sha256"]:
        raise ValueError("reference and candidate target_sha256 differ")
    geom_raw = record(ref_manifest["geometry"])
    geometry = GlimmerGeometry(
        num_layers=integer(geom_raw["num_layers"]),
        hidden_size=integer(geom_raw["hidden_size"]),
        vocab_size=integer(geom_raw["vocab_size"]),
        hf_taps=tuple(integer(v) for v in sequence(geom_raw["hf_target_layer_ids"])),
        gguf_taps=tuple(integer(v) for v in sequence(geom_raw["gguf_taps"])),
        group_size=integer(geom_raw["group_size"]),
    )

    operand: Tensor | None = None
    norm_gamma: np.ndarray[tuple[int], np.dtype[np.float32]] | None = None
    if fc_path is not None:
        fc_t, gamma_t, _ = load_fc_weight_file(
            fc_path, expected_hidden=geometry.hidden_size, expected_taps=geometry.gguf_taps
        )
        operand = fc_t
        norm_gamma = None if gamma_t is None else gamma_t.numpy().astype(np.float32)

    ref_rows = {string(record(r)["id"]): record(r) for r in sequence(ref_manifest["records"])}
    cand_rows = {string(record(r)["id"]): record(r) for r in sequence(cand_manifest["records"])}
    if set(ref_rows) != set(cand_rows):
        raise ValueError("reference and candidate record ID sets differ")

    raw_e = raw_n = nrm_e = nrm_n = max_abs = 0.0
    ref_bytes = cand_bytes = 0
    for rid in sorted(ref_rows):
        rmeta = read_json(resolve_ref(ref_rows[rid]["metadata"], ref_root, verify=True))
        cmeta = read_json(resolve_ref(cand_rows[rid]["metadata"], cand_root, verify=True))
        for key in (
            "input_tokens",
            "prompt_tokens",
            "logit_positions",
            "greedy_ids",
            "eog_ids",
            "supervised_spans",
        ):
            if rmeta.get(key) != cmeta.get(key):
                raise ValueError(f"parity mismatch on {key} for {rid}")
        if capture_supervision(rid, rmeta, min_labels=3) != capture_supervision(
            rid, cmeta, min_labels=3
        ):
            raise ValueError(f"supervision window mismatch for {rid}")

        proj = (
            operand
            if (ref_mode == "raw_5tap_f16" and cand_mode in {"fused_f16", "fused_int8"})
            else None
        )
        ref_mat = _load_record_matrix(
            ref_rows[rid], ref_root, storage_mode=ref_mode, geometry=geometry, operand=proj
        )
        cand_mat = _load_record_matrix(
            cand_rows[rid], cand_root, storage_mode=cand_mode, geometry=geometry
        )
        if ref_mat.shape != cand_mat.shape:
            raise ValueError(
                f"matrix shape mismatch for {rid}: {ref_mat.shape} vs {cand_mat.shape}"
            )
        spikes = np.arange(min(10, ref_mat.shape[1]), dtype=np.intp)
        stats = measure_roundtrip(
            ref_mat,
            cand_mat,
            spikes,
            norm_gamma=norm_gamma if ref_mat.shape[1] == geometry.hidden_size else None,
        )
        raw_e += stats["raw_e"]
        raw_n += stats["raw_n"]
        nrm_e += stats["nrm_e"]
        nrm_n += stats["nrm_n"]
        max_abs = max(max_abs, stats["max_abs"])

        for fref in sequence(ref_rows[rid]["files"]):
            p = resolve_ref(fref, ref_root, verify=False)
            if p.name.startswith("layer-") or p.name in {
                "fused.f16",
                CODEC_FILENAME,
                RAW_5TAP_CODEC_FILENAME,
            }:
                ref_bytes += p.stat().st_size
        for fref in sequence(cand_rows[rid]["files"]):
            p = resolve_ref(fref, cand_root, verify=False)
            if p.name.startswith("layer-") or p.name in {
                "fused.f16",
                CODEC_FILENAME,
                RAW_5TAP_CODEC_FILENAME,
            }:
                cand_bytes += p.stat().st_size

    return {
        "status": "parity_ok",
        "records": len(ref_rows),
        "reference_mode": ref_mode,
        "candidate_mode": cand_mode,
        "exact_token_and_supervision_parity": True,
        "raw_rel_l2": math.sqrt(raw_e / max(raw_n, 1e-12)),
        "rmsnorm_rel_l2": math.sqrt(nrm_e / max(nrm_n, 1e-12)),
        "max_abs": max_abs,
        "reference_feature_bytes": ref_bytes,
        "candidate_feature_bytes": cand_bytes,
        "compression_ratio": ref_bytes / cand_bytes if cand_bytes else 0.0,
    }
