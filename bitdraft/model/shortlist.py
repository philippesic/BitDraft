from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
from gguf.constants import GGMLQuantizationType, GGUFValueType

from bitdraft.config import MAXIMUM_SLOTS
from bitdraft.data.protection import has_heldout_identity, has_heldout_record_identity
from bitdraft.data.screen import ScreenGuard, capture_source
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    file_ref,
    integer,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
    write_json,
)
from bitdraft.model.a8 import (
    DERIVED_KEY,
    NO_VOCAB_MODEL,
    ROWS_ONLY_KEY,
    ROWS_TENSOR,
    SHORTLIST_FROZEN_KEY,
    SHORTLIST_KEY,
    SHORTLIST_MIXTURE_KEY,
    SHORTLIST_QUANTIZER_KEY,
    SHORTLIST_RULE_KEY,
    SHORTLIST_SIZE_KEY,
    SHORTLIST_SOURCE_KEY,
    SHORTLIST_TARGET_TABLE_KEY,
    TIED_KEY,
    VocabContract,
    parse_target_table,
    validate_vocab_shortlist_contract,
    validate_w1ax_v2_contract,
)
from bitdraft.model.export import ExportTensor, stream_gguf
from bitdraft.model.gguf_io import (
    FastGGUFReader,
    FastGGUFWriter,
    FastTensor,
    fields_equal,
    open_gguf,
)
from bitdraft.model.weights import (
    NativeArray,
    PayloadBytes,
    quant_type,
)
from bitdraft.supervision import prompt_identity, record_names, training_windows

__all__ = [
    "DERIVED_KEY",
    "FROZEN_SHORTLIST_RULE",
    "ROWS_ONLY_KEY",
    "ROWS_TENSOR",
    "SHORTLIST_FROZEN_KEY",
    "SHORTLIST_KEY",
    "SHORTLIST_MIXTURE_KEY",
    "SHORTLIST_QUANTIZER_KEY",
    "SHORTLIST_RULE",
    "SHORTLIST_RULE_KEY",
    "SHORTLIST_SIZE_KEY",
    "SHORTLIST_SOURCE_KEY",
    "SHORTLIST_TARGET_TABLE_KEY",
    "TIED_KEY",
    "build_shortlist",
    "label_frequencies",
    "load_shortlist_i32",
    "pack_shortlist_i32",
    "parse_target_table",
    "tensor_raw_sha256",
    "verify_shortlist_gguf",
]

SHORTLIST_RULE = (
    "the N most frequent target tokens at distinct supervised positions of a TRAIN mixture, "
    "ties by token id, stored in ascending token order; the runtime adds every token of the "
    "request so far"
)
FROZEN_SHORTLIST_RULE = (
    "frozen ascending int32 token id list applied without reranking; "
    "the runtime adds every token of the request so far"
)
MIXTURE_COMPONENTS = {"corpus-mixture-v1": "corpus-v1", "fused-mixture-v1": "fused-corpus-v1"}

_UNCONVERTIBLE_TARGET_TYPES = frozenset(
    {
        GGMLQuantizationType.I8,
        GGMLQuantizationType.I16,
        GGMLQuantizationType.I32,
        GGMLQuantizationType.I64,
    }
)


class _DefaultSize:
    pass


_DEFAULT_SIZE = _DefaultSize()


def tensor_raw_sha256(tensor: FastTensor) -> str:
    data = tensor.data
    if not data.flags["C_CONTIGUOUS"]:
        data = np.ascontiguousarray(data)
    view = data.data.cast("B")
    digest = hashlib.sha256()
    step = 4 * 1024 * 1024
    for offset in range(0, len(view), step):
        digest.update(view[offset : offset + step])
    return digest.hexdigest()


def pack_shortlist_i32(tokens: Sequence[int]) -> bytes:
    arr = np.asarray(tokens, dtype="<i4")
    return arr.tobytes()


def load_shortlist_i32(path: Path, vocab_size: int | None = None) -> tuple[tuple[int, ...], str]:
    raw = path.read_bytes()
    if not raw or len(raw) % 4 != 0:
        raise ValueError("shortlist.i32 must be a non-empty little-endian int32 file")
    arr = np.frombuffer(raw, dtype="<i4")
    if int(arr[0]) < 0 or (arr.size > 1 and not bool(np.all(arr[1:] > arr[:-1]))):
        raise ValueError("shortlist.i32 must contain strictly ascending non-negative token ids")
    if vocab_size is not None and int(arr[-1]) >= vocab_size:
        raise ValueError("shortlist.i32 token ids exceed the vocabulary")
    return tuple(int(v) for v in arr.tolist()), sha256_bytes(raw)


def _corpus_sources(
    corpus_path: Path, raw: Record
) -> tuple[list[tuple[Path, Record]], set[str], bool]:
    resolved = corpus_path.resolve()
    protected = {"heldout24", *(string(v).strip() for v in sequence(raw.get("protected", [])))}
    is_min3_wrapper = raw.get("schema") == "fused-replay-min3-v1"
    if is_min3_wrapper:
        resolved = resolve_ref(raw["source"], resolved.parent, verify=True)
        raw = read_json(resolved)
        protected.update(string(v).strip() for v in sequence(raw.get("protected", [])))
    schema = raw.get("schema")
    if isinstance(schema, str) and schema in MIXTURE_COMPONENTS:
        kind = MIXTURE_COMPONENTS[schema]
        root, target = resolved.parent, raw.get("target_sha256")
        sources: list[tuple[Path, Record]] = []
        for value in sequence(raw["components"]):
            component = record(value)
            if component.get("kind") != kind:
                raise ValueError("label frequencies read direct " + kind + " components only")
            source_path = resolve_ref(component["source"], root, verify=True)
            corpus = read_json(source_path)
            if target is not None and corpus.get("target_sha256") != target:
                raise ValueError("mixture component target differs")
            if kind == "fused-corpus-v1" and corpus.get("schema") != kind:
                raise ValueError("fused mixture components must be fused-corpus-v1 manifests")
            protected.update(string(v).strip() for v in sequence(corpus.get("protected", [])))
            sources.append((source_path, corpus))
        return sources, protected, is_min3_wrapper
    if schema in (1, "fused-corpus-v1") or "records" in raw:
        return [(resolved, raw)], protected, is_min3_wrapper
    raise ValueError("label frequencies require a corpus or mixture manifest")


def _resolve_ranking_policy(
    is_min3_wrapper: bool, min_labels: int | None, slots: int | None
) -> tuple[int, int]:
    effective_min_labels = (3 if is_min3_wrapper else 15) if min_labels is None else min_labels
    effective_slots = (4 if is_min3_wrapper else MAXIMUM_SLOTS) if slots is None else slots
    if type(effective_min_labels) is not int or not 1 <= effective_min_labels <= 15:
        raise ValueError("min_labels must be between 1 and 15")
    if type(effective_slots) is not int or not 2 <= effective_slots <= MAXIMUM_SLOTS:
        raise ValueError("slots must be between 2 and 16")
    return effective_min_labels, effective_slots


def _label_frequencies_with_policy(
    corpus_path: Path,
    min_labels: int | None = None,
    slots: int | None = None,
) -> tuple[list[tuple[int, int]], Record]:
    counts: dict[int, int] = {}
    raw = read_json(corpus_path)
    sources, protected, is_min3_wrapper = _corpus_sources(corpus_path, raw)
    has_matched = False
    has_unmatched = False
    for _, corpus in sources:
        for item in sequence(corpus["records"]):
            row = record(item)
            if row.get("role") != "train":
                raise ValueError("label frequencies require TRAIN records only")
            if "matched_anchors" in row:
                has_matched = True
            else:
                has_unmatched = True
    if (
        not is_min3_wrapper
        and has_matched
        and has_unmatched
        and (min_labels is None or slots is None)
    ):
        raise ValueError(
            "corpus mixes matched-anchor and standard supervision records; "
            "specify explicit min_labels and slots"
        )
    use_min3_default = is_min3_wrapper or (has_matched and not has_unmatched)
    effective_min_labels, effective_slots = _resolve_ranking_policy(
        use_min3_default, min_labels, slots
    )
    ranking_policy: Record = {"min_labels": effective_min_labels, "slots": effective_slots}
    guard = ScreenGuard(protected, "fit")
    prompts: set[str] = set()
    ids: set[str] = set()
    for source_path, corpus in sources:
        root = source_path.parent
        for item in sequence(corpus["records"]):
            row = record(item)
            name = string(row["id"]).strip()
            names = record_names(row)
            if names & protected or has_heldout_identity(names) or has_heldout_record_identity(row):
                raise ValueError("protected or heldout24 record refused in label frequencies")
            meta_path = resolve_ref(row["metadata"], root, verify=True)
            metadata = read_json(meta_path)
            prompt = prompt_identity(metadata)
            if row.get("ancestry") != "verified":
                raise ValueError("unverified shortlist provenance")
            if metadata.get("target_sha256", corpus.get("target_sha256")) != corpus.get(
                "target_sha256"
            ):
                raise ValueError("shortlist record target mismatch")
            guard.check(
                row,
                prompt,
                string(corpus["target_sha256"]),
                metadata,
                source=capture_source(row, root),
                metadata_root=meta_path.parent,
            )
            if prompt in protected:
                raise ValueError("protected tokenized prompt in label frequencies")
            if prompt in prompts or name in ids:
                raise ValueError("duplicate prompt or record in label frequencies")
            prompts.add(prompt)
            ids.add(name)
            positions = {
                window.anchor + offset: token
                for window in training_windows(row, metadata, effective_min_labels, False)
                for offset, token in enumerate(window.labels[: effective_slots - 1])
            }
            for token in positions.values():
                counts[token] = counts.get(token, 0) + 1
    freqs = [(token, counts[token]) for _, token in sorted((-c, t) for t, c in counts.items())]
    return freqs, ranking_policy


def label_frequencies(
    corpus_path: Path,
    min_labels: int | None = None,
    slots: int | None = None,
) -> list[tuple[int, int]]:
    freqs, _ = _label_frequencies_with_policy(corpus_path, min_labels=min_labels, slots=slots)
    return freqs


def _find_tensor(reader: FastGGUFReader, name: str) -> FastTensor:
    found = [tensor for tensor in reader.tensors if tensor.name == name]
    if len(found) != 1:
        raise ValueError("tensor missing or repeated: " + name)
    return found[0]


def _validate_gguf_base_contract(
    reader: FastGGUFReader,
) -> tuple[str, int, int | None, int, bool, VocabContract]:
    w1ax = validate_w1ax_v2_contract(
        reader,
        require_all_wsp_projections=True,
        require_config_hash=True,
        require_tied=True,
    )
    if w1ax.n_embd < 256 or w1ax.n_embd % 256 != 0:
        raise ValueError("dflash.embedding_length must be divisible by 256")
    vocab = validate_vocab_shortlist_contract(
        reader,
        n_embd=w1ax.n_embd,
        require_mask_token=True,
        require_output_in_full=True,
        require_q4k_head=True,
    )
    assert w1ax.config_hash is not None
    assert vocab.mask_token_id is not None
    return (
        w1ax.config_hash,
        w1ax.n_embd,
        vocab.n_vocab_tokens,
        vocab.mask_token_id,
        w1ax.package_kind == "wsp",
        vocab,
    )


def _check_target_and_rows(
    drafter: FastGGUFReader,
    target_path: Path,
    n_embd: int,
    n_vocab: int | None,
    tokens: tuple[int, ...],
    mask_id: int,
    *,
    expected_q4k_rows: PayloadBytes | None,
    expected_row_ids: Sequence[int] | None,
    quantizer_path: Path | None,
) -> Record:
    if quantizer_path is not None and (
        not quantizer_path.is_file() or not os.access(quantizer_path, os.X_OK)
    ):
        raise ValueError("quantizer binary must be an executable file: " + str(quantizer_path))
    with open_gguf(target_path) as target:
        tgt_embd = _find_tensor(target, "token_embd.weight")
        tgt_shape = tuple(int(v) for v in tgt_embd.shape.tolist())
        if len(tgt_shape) != 2 or tgt_shape[0] != n_embd:
            raise ValueError(
                f"target token_embd.weight shape {tgt_shape} differs from drafter embedding_length {n_embd}"
            )
        tgt_n_vocab = tgt_shape[1]
        if n_vocab is not None and tgt_n_vocab != n_vocab:
            raise ValueError(
                f"target token_embd.weight shape {tgt_shape} differs from drafter ({n_embd}, {n_vocab})"
            )
        if tgt_n_vocab <= max(tokens) or tgt_n_vocab <= mask_id:
            raise ValueError("shortlist or mask_token_id exceeds target token_embd.weight rows")
        if tgt_embd.tensor_type in _UNCONVERTIBLE_TARGET_TYPES:
            raise ValueError(
                f"target token_embd.weight type {tgt_embd.tensor_type.name} is not convertible"
            )
        for key in ("tokenizer.ggml.model", "tokenizer.ggml.tokens", "tokenizer.ggml.eos_token_id"):
            if key in drafter.fields and key in target.fields:
                if not fields_equal(drafter.fields[key], target.fields[key]):
                    raise ValueError("target tokenizer differs from drafter: " + key)
        if "tokenizer.ggml.model" in target.fields:
            tgt_model = string(target.fields["tokenizer.ggml.model"].contents())
            if tgt_model == NO_VOCAB_MODEL:
                raise ValueError("target tokenizer.ggml.model cannot be no_vocab")

        table_sha = tensor_raw_sha256(tgt_embd)
        target_table = f"{tgt_embd.tensor_type.value}:{table_sha}"
        target_file_sha = sha256_file(target_path)
        source_tag = f"token_embd.weight {target_file_sha}"
        quantizer_sha = sha256_file(quantizer_path) if quantizer_path is not None else None

        row_mode = "metadata-only"
        checked_rows = 0
        if expected_q4k_rows is not None and expected_row_ids is not None:
            ids_arr = np.asarray(expected_row_ids, dtype=np.int64)
            if expected_q4k_rows.shape[0] != ids_arr.size:
                raise ValueError("expected Q4_K row count does not match row id list")
            q4_row_bytes = (n_embd // 256) * 144
            if expected_q4k_rows.shape != (ids_arr.size, q4_row_bytes):
                raise ValueError("expected Q4_K row width mismatch")
            tgt_bytes = cast(PayloadBytes, np.ascontiguousarray(tgt_embd.data)).reshape(
                tgt_n_vocab, -1
            )
            tgt_type_name = tgt_embd.tensor_type.name
            if tgt_type_name == "Q4_K" and quantizer_path is None:
                for start in range(0, ids_arr.size, 4096):
                    stop = min(ids_arr.size, start + 4096)
                    actual = tgt_bytes[ids_arr[start:stop]]
                    wanted = expected_q4k_rows[start:stop]
                    if not np.array_equal(actual, wanted):
                        bad_rel = int(np.flatnonzero(np.any(actual != wanted, axis=1))[0])
                        bad_tok = int(ids_arr[start + bad_rel])
                        raise ValueError(
                            f"target token_embd.weight Q4_K row differs from drafter at token {bad_tok}"
                        )
                row_mode = "bit-exact-q4k"
                checked_rows = int(ids_arr.size)
            elif quantizer_path is not None:
                with tempfile.TemporaryDirectory(prefix="shortlist-target-") as tmp_dir:
                    root = Path(tmp_dir)
                    src_bin = root / "target_rows.bin"
                    dst_bin = root / "derived_rows.q4k"
                    with src_bin.open("wb") as sink:
                        for start in range(0, ids_arr.size, 4096):
                            stop = min(ids_arr.size, start + 4096)
                            sink.write(
                                np.ascontiguousarray(tgt_bytes[ids_arr[start:stop]]).tobytes()
                            )
                    completed = subprocess.run(
                        [
                            str(quantizer_path),
                            tgt_type_name,
                            "Q4_K",
                            str(ids_arr.size),
                            str(n_embd),
                            str(src_bin),
                            str(dst_bin),
                            "1",
                        ],
                        capture_output=True,
                        check=False,
                        timeout=3600,
                    )
                    if completed.returncode != 0:
                        raise ValueError(
                            "table quantizer failed during target verification: "
                            + completed.stderr.decode(errors="replace").strip()
                        )
                    expected_bytes = ids_arr.size * q4_row_bytes
                    if dst_bin.stat().st_size != expected_bytes:
                        raise ValueError("table quantizer output size mismatch")
                    with dst_bin.open("rb") as produced_bin:
                        for start in range(0, ids_arr.size, 4096):
                            stop = min(ids_arr.size, start + 4096)
                            chunk_rows = stop - start
                            raw = produced_bin.read(chunk_rows * q4_row_bytes)
                            actual = np.frombuffer(raw, dtype=np.uint8).reshape(
                                chunk_rows, q4_row_bytes
                            )
                            wanted = expected_q4k_rows[start:stop]
                            if not np.array_equal(actual, wanted):
                                bad_rel = int(np.flatnonzero(np.any(actual != wanted, axis=1))[0])
                                bad_tok = int(ids_arr[start + bad_rel])
                                raise ValueError(
                                    f"target {tgt_type_name}->Q4_K row differs from drafter at token {bad_tok}"
                                )
                row_mode = "bit-exact-quantizer"
                checked_rows = int(ids_arr.size)
            else:
                raise ValueError(
                    f"target token_embd.weight is {tgt_type_name}; pass --quantizer "
                    f"(binary-quantize-table) to verify bit-exact {tgt_type_name}->Q4_K equivalence"
                )

    return {
        "target": file_ref(target_path),
        "target_embd_type": tgt_embd.tensor_type.name,
        "target_embd_type_id": int(tgt_embd.tensor_type.value),
        "target_embd_sha256": table_sha,
        "target_table": target_table,
        "source": source_tag,
        "quantizer_sha256": quantizer_sha,
        "row_verification": row_mode,
        "rows_verified": checked_rows,
        "mask_token_id": mask_id,
        "mask_in_shortlist": mask_id in set(tokens),
    }


def _write_variant(
    output: Path,
    source: FastGGUFReader,
    added: list[tuple[str, object]],
    inserted: dict[str, tuple[str, PayloadBytes, str]],
    dropped: frozenset[str] = frozenset(),
) -> None:
    writer = FastGGUFWriter(None, "dflash")
    overridden = {key for key, _ in added}
    writer.copy_fields(source, skip=overridden | {"general.architecture"})
    for key, value in added:
        if key == SHORTLIST_KEY and isinstance(value, list):
            writer.add_key_value(
                key,
                cast(list[object], value),
                GGUFValueType.ARRAY,
                GGUFValueType.INT32,
            )
        elif isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, int):
            writer.add_uint32(key, value)
        elif isinstance(value, list):
            writer.add_array(key, cast(list[object], value))
        else:
            raise ValueError("unsupported shortlist metadata value: " + key)
    outputs: list[ExportTensor] = []
    for tensor in source.tensors:
        if tensor.name in inserted:
            name, data, kind_name = inserted[tensor.name]
            outputs.append(ExportTensor(name, data, quant_type(kind_name), kind_name))
        if tensor.name not in dropped:
            outputs.append(
                ExportTensor(
                    tensor.name,
                    cast(NativeArray, np.ascontiguousarray(cast(NativeArray, tensor.data))),
                    tensor.tensor_type,
                    tensor.tensor_type.name,
                )
            )
    stream_gguf(output, writer, outputs)


def _verify_rows_only(path: Path, tokens: tuple[int, ...], head_rows: PayloadBytes) -> Record:
    with open_gguf(path) as produced:
        fields = produced.fields
        if (
            (
                ROWS_ONLY_KEY not in fields
                or fields[ROWS_ONLY_KEY].types != [GGUFValueType.BOOL]
                or fields[ROWS_ONLY_KEY].contents() is not True
            )
            or DERIVED_KEY in fields
            or (
                SHORTLIST_KEY not in fields
                or fields[SHORTLIST_KEY].types != [GGUFValueType.ARRAY, GGUFValueType.INT32]
                or fields[SHORTLIST_KEY].contents() != list(tokens)
            )
            or (
                TIED_KEY not in fields
                or fields[TIED_KEY].types != [GGUFValueType.BOOL]
                or fields[TIED_KEY].contents() is not True
            )
            or any(tensor.name == "output.weight" for tensor in produced.tensors)
        ):
            raise ValueError("shortlist-only file metadata or tensors differ")
        table = _find_tensor(produced, ROWS_TENSOR)
        width = int(head_rows.shape[1])
        if table.tensor_type.name != "Q4_K" or tuple(int(v) for v in table.shape.tolist()) != (
            width // 144 * 256,
            len(tokens),
        ):
            raise ValueError("shortlist-only rows have wrong type or geometry")
        stored = cast(PayloadBytes, np.ascontiguousarray(cast(PayloadBytes, table.data))).reshape(
            len(tokens), width
        )
        token_idx = np.asarray(tokens, dtype=np.int64)
        for start in range(0, len(tokens), 4096):
            stop = min(len(tokens), start + 4096)
            expected_chunk = head_rows[token_idx[start:stop]]
            actual_chunk = stored[start:stop]
            if not np.array_equal(actual_chunk, expected_chunk):
                bad_rel = int(np.flatnonzero(np.any(actual_chunk != expected_chunk, axis=1))[0])
                bad = start + bad_rel
                raise ValueError(f"shortlist-only row {bad} differs from export row {tokens[bad]}")
        rows_sha = hashlib.sha256(stored.data.cast("B")).hexdigest()
    return {
        "rows_compared": len(tokens),
        "byte_identical": True,
        "rows_sha256": rows_sha,
    }


def _verify_derived(path: Path, tokens: tuple[int, ...]) -> None:
    with open_gguf(path) as produced:
        fields = produced.fields
        if (
            (
                ROWS_ONLY_KEY not in fields
                or fields[ROWS_ONLY_KEY].types != [GGUFValueType.BOOL]
                or fields[ROWS_ONLY_KEY].contents() is not True
            )
            or (
                DERIVED_KEY not in fields
                or fields[DERIVED_KEY].types != [GGUFValueType.UINT32]
                or fields[DERIVED_KEY].contents() != quant_type("Q4_K").value
            )
            or (
                SHORTLIST_KEY not in fields
                or fields[SHORTLIST_KEY].types != [GGUFValueType.ARRAY, GGUFValueType.INT32]
                or fields[SHORTLIST_KEY].contents() != list(tokens)
            )
            or (
                TIED_KEY not in fields
                or fields[TIED_KEY].types != [GGUFValueType.BOOL]
                or fields[TIED_KEY].contents() is not True
            )
            or any(tensor.name in {"output.weight", ROWS_TENSOR} for tensor in produced.tensors)
        ):
            raise ValueError("derived shortlist file metadata or tensors differ")


def verify_shortlist_gguf(
    compact_path: Path,
    *,
    source_path: Path | None = None,
    shortlist_i32: Path | None = None,
    target_path: Path | None = None,
    quantizer_path: Path | None = None,
    require_target_table: bool = False,
) -> Record:
    if quantizer_path is not None and target_path is None:
        raise ValueError("quantizer_path requires target_path")
    with open_gguf(compact_path) as produced:
        config_hash, n_embd, n_vocab_tokens, mask_id, is_wsp, vocab = _validate_gguf_base_contract(
            produced
        )
        fields = produced.fields
        if vocab.vocab_mode == "full":
            raise ValueError("dflash.vocab_shortlist must be an INT32 array")
        sl_field = fields[SHORTLIST_KEY]
        tokens = tuple(integer(v) for v in sequence(sl_field.contents()))
        tokens_sha = sha256_bytes(pack_shortlist_i32(tokens))

        if shortlist_i32 is not None:
            expected_tokens, expected_sha = load_shortlist_i32(
                shortlist_i32, vocab_size=n_vocab_tokens
            )
            if tokens != expected_tokens or tokens_sha != expected_sha:
                raise ValueError("embedded shortlist differs from frozen shortlist.i32")

        tensors = {t.name: t for t in produced.tensors}
        mode = "full" if vocab.vocab_mode == "full_shortlist" else vocab.vocab_mode
        target_table_val = vocab.target_table
        if target_table_val is None and require_target_table:
            raise ValueError("missing required dflash.vocab_shortlist.target_table guard metadata")

        provenance: Record = {
            "mixture": string(fields[SHORTLIST_MIXTURE_KEY].contents())
            if SHORTLIST_MIXTURE_KEY in fields
            else None,
            "frozen_sha256": vocab.frozen_sha256,
            "rule": string(fields[SHORTLIST_RULE_KEY].contents())
            if SHORTLIST_RULE_KEY in fields
            else None,
            "source": vocab.source_tag,
            "quantizer": vocab.quantizer_sha256,
            "target_table": target_table_val,
        }

        non_vocab_matched: int | None = None
        source_n_vocab: int | None = n_vocab_tokens
        source_head_rows: PayloadBytes | None = None
        if source_path is not None:
            with open_gguf(source_path) as source:
                src_cfg, src_embd, src_vocab_tok, src_mask, src_is_wsp, src_vocab = (
                    _validate_gguf_base_contract(source)
                )
                if src_cfg != config_hash or src_is_wsp != is_wsp or src_mask != mask_id:
                    raise ValueError("compact GGUF base contract differs from source GGUF")
                if src_vocab.vocab_mode != "full":
                    raise ValueError("source GGUF must not already carry a shortlist")
                src_head = _find_tensor(source, "output.weight")
                src_head_shape = tuple(int(v) for v in src_head.shape.tolist())
                if src_embd != n_embd:
                    raise ValueError("compact embedding_length differs from source output.weight")
                source_n_vocab = src_head_shape[1]
                if src_vocab_tok is not None and src_vocab_tok != source_n_vocab:
                    raise ValueError("source tokenizer.ggml.tokens length differs from vocab rows")
                if tokens[-1] >= source_n_vocab or mask_id >= source_n_vocab:
                    raise ValueError("shortlist or mask_token_id exceeds source vocabulary rows")

                src_non_sl = {
                    k
                    for k in source.fields
                    if not k.startswith("GGUF.")
                    and k != SHORTLIST_KEY
                    and not k.startswith(SHORTLIST_KEY + ".")
                }
                dst_non_sl = {
                    k
                    for k in fields
                    if not k.startswith("GGUF.")
                    and k != SHORTLIST_KEY
                    and not k.startswith(SHORTLIST_KEY + ".")
                }
                if src_non_sl != dst_non_sl:
                    raise ValueError("non-shortlist metadata keys differ from source GGUF")
                for key in sorted(src_non_sl):
                    if not fields_equal(fields[key], source.fields[key]):
                        raise ValueError("non-shortlist metadata differs from source: " + key)

                src_tensors = {t.name: t for t in source.tensors}
                expected_non_vocab = set(src_tensors) - {"output.weight"}
                actual_non_vocab = set(tensors) - {"output.weight", ROWS_TENSOR}
                if actual_non_vocab != expected_non_vocab:
                    raise ValueError("non-vocabulary tensor inventory differs from source GGUF")
                for name in sorted(expected_non_vocab):
                    st, dt = src_tensors[name], tensors[name]
                    if (
                        dt.tensor_type != st.tensor_type
                        or tuple(int(v) for v in dt.shape.tolist())
                        != tuple(int(v) for v in st.shape.tolist())
                        or not np.array_equal(
                            np.ascontiguousarray(dt.data).view(np.uint8).reshape(-1),
                            np.ascontiguousarray(st.data).view(np.uint8).reshape(-1),
                        )
                    ):
                        raise ValueError("non-vocabulary tensor differs from source: " + name)
                non_vocab_matched = len(expected_non_vocab)
                head_rows = cast(
                    PayloadBytes, np.ascontiguousarray(cast(PayloadBytes, src_head.data))
                ).reshape(source_n_vocab, -1)
                if mode == "rows_only":
                    _verify_rows_only(compact_path, tokens, head_rows)
                elif mode == "full":
                    if not np.array_equal(
                        np.ascontiguousarray(tensors["output.weight"].data)
                        .view(np.uint8)
                        .reshape(-1),
                        head_rows.view(np.uint8).reshape(-1),
                    ):
                        raise ValueError("output.weight differs from source GGUF")
                if target_path is not None:
                    source_head_rows = np.array(head_rows, copy=True)

        target_info: Record | None = None
        if target_path is not None:
            check_ids: list[int] | None = None
            check_rows: PayloadBytes | None = None
            if source_head_rows is not None:
                assert source_n_vocab is not None
                in_sl = set(tokens)
                extras: list[int] = []
                if mask_id not in in_sl:
                    extras.append(mask_id)
                for candidate in range(source_n_vocab):
                    if candidate not in in_sl and candidate != mask_id:
                        extras.append(candidate)
                        break
                check_ids = [*tokens, *extras]
                check_rows = cast(
                    PayloadBytes,
                    np.ascontiguousarray(source_head_rows[np.asarray(check_ids, dtype=np.int64)]),
                )
            elif mode == "rows_only":
                check_ids = list(tokens)
                check_rows = cast(
                    PayloadBytes,
                    np.ascontiguousarray(cast(PayloadBytes, tensors[ROWS_TENSOR].data)),
                ).reshape(len(tokens), -1)
            elif mode == "full":
                out_t_full = tensors["output.weight"]
                full_vocab_rows = int(out_t_full.shape.tolist()[1])
                source_n_vocab = full_vocab_rows
                out_rows = cast(
                    PayloadBytes,
                    np.ascontiguousarray(cast(PayloadBytes, out_t_full.data)),
                ).reshape(full_vocab_rows, -1)
                in_sl = set(tokens)
                extras = [mask_id] if mask_id not in in_sl else []
                check_ids = [*tokens, *extras]
                check_rows = cast(
                    PayloadBytes,
                    np.ascontiguousarray(out_rows[np.asarray(check_ids, dtype=np.int64)]),
                )
            elif quantizer_path is not None:
                raise ValueError(
                    "quantizer_path on a derived GGUF requires --source with output.weight "
                    "to compare quantized rows against"
                )
            target_info = _check_target_and_rows(
                produced,
                target_path,
                n_embd,
                source_n_vocab,
                tokens,
                mask_id,
                expected_q4k_rows=check_rows,
                expected_row_ids=check_ids,
                quantizer_path=quantizer_path,
            )
            if target_table_val is not None and target_info["target_table"] != target_table_val:
                raise ValueError(
                    f"target_table mismatch: drafter expects {target_table_val}, "
                    f"target has {target_info['target_table']}"
                )
            if provenance["source"] is not None:
                target_info["source_file_matches_provenance"] = (
                    provenance["source"] == target_info["source"]
                )
            if provenance["quantizer"] is not None and target_info["quantizer_sha256"] is not None:
                target_info["quantizer_matches_provenance"] = (
                    provenance["quantizer"] == target_info["quantizer_sha256"]
                )

    return {
        "schema": "shortlist-verify-v1",
        "path": str(compact_path),
        "bytes": compact_path.stat().st_size,
        "sha256": sha256_file(compact_path),
        "config_hash": config_hash,
        "mode": mode,
        "is_wsp": is_wsp,
        "rows": len(tokens),
        "tokens_sha256": tokens_sha,
        "tensors": len(tensors),
        "non_vocab_tensors_matched": non_vocab_matched,
        "provenance": provenance,
        "target_verification": target_info,
    }


def build_shortlist(
    export_path: Path,
    corpus_path: Path | None,
    output_dir: Path,
    size: int | None | _DefaultSize = _DEFAULT_SIZE,
    rows_only: bool = True,
    derived: bool = False,
    min_labels: int | None = None,
    slots: int | None = None,
    *,
    shortlist_i32: Path | None = None,
    full: bool = True,
    target_path: Path | None = None,
    quantizer_path: Path | None = None,
) -> Record:
    if corpus_path is not None and shortlist_i32 is not None:
        raise ValueError("provide either corpus_path or shortlist_i32, not both")
    if corpus_path is None and shortlist_i32 is None:
        raise ValueError("provide either corpus_path or shortlist_i32")
    if shortlist_i32 is not None and (min_labels is not None or slots is not None):
        raise ValueError("cannot combine min_labels or slots with shortlist_i32")
    if not full and not rows_only and not derived:
        raise ValueError("at least one output variant (full, rows_only, or derived) is required")
    if quantizer_path is not None and target_path is None:
        raise ValueError("quantizer_path requires target_path")
    if target_path is not None and not (rows_only or derived):
        raise ValueError("target_path applies only to rows_only or derived variants")

    resolved_size: int | None
    if isinstance(size, _DefaultSize):
        resolved_size = None if shortlist_i32 is not None else 65536
    else:
        resolved_size = size
    if resolved_size is not None and (type(resolved_size) is not int or resolved_size < 1):
        raise ValueError("shortlist size must be a positive integer or None")

    with open_gguf(export_path) as source:
        config_hash, n_embd, n_vocab_tokens, mask_id, is_wsp, src_vocab = (
            _validate_gguf_base_contract(source)
        )
        if src_vocab.vocab_mode != "full":
            raise ValueError("export must be a W1_M export without an existing shortlist")
        head = _find_tensor(source, "output.weight")
        head_shape = tuple(int(v) for v in head.shape.tolist())
        rows = head_shape[1]

        total_labels: int | None = None
        distinct_labels: int | None = None
        coverage: float | None = None
        ranking_policy: Record | None = None
        if shortlist_i32 is not None:
            tokens, tokens_sha = load_shortlist_i32(shortlist_i32, vocab_size=rows)
            if resolved_size is not None and resolved_size != len(tokens):
                raise ValueError(
                    f"frozen shortlist has {len(tokens)} ids, not size {resolved_size}; "
                    "refusing to truncate or rerank"
                )
            payload = pack_shortlist_i32(tokens)
            keys: list[tuple[str, object]] = [
                (SHORTLIST_KEY, list(tokens)),
                (SHORTLIST_SIZE_KEY, len(tokens)),
                (SHORTLIST_FROZEN_KEY, tokens_sha),
                (SHORTLIST_RULE_KEY, FROZEN_SHORTLIST_RULE),
            ]
            shortlist_record: Record = {
                "schema": "vocabulary-shortlist-v1",
                "mode": "frozen",
                "rule": FROZEN_SHORTLIST_RULE,
                "size": len(tokens),
                "rows": len(tokens),
                "frozen_shortlist": file_ref(shortlist_i32),
                "tokens_sha256": tokens_sha,
            }
        else:
            assert corpus_path is not None
            freqs, ranking_policy = _label_frequencies_with_policy(
                corpus_path, min_labels=min_labels, slots=slots
            )
            if not freqs:
                raise ValueError("TRAIN corpus has no labels for a shortlist")
            chosen = freqs if resolved_size is None else freqs[:resolved_size]
            tokens = tuple(sorted(token for token, _ in chosen))
            if max(tokens) >= rows:
                raise ValueError("shortlist tokens exceed the vocabulary")
            total_labels = sum(count for _, count in freqs)
            distinct_labels = len(freqs)
            coverage = sum(count for _, count in chosen) / total_labels if total_labels else None
            corpus_sha256 = sha256_file(corpus_path)
            payload = pack_shortlist_i32(tokens)
            tokens_sha = sha256_bytes(payload)
            keys = [
                (SHORTLIST_KEY, list(tokens)),
                (SHORTLIST_SIZE_KEY, len(tokens) if resolved_size is not None else 0),
                (SHORTLIST_MIXTURE_KEY, corpus_sha256),
                (SHORTLIST_RULE_KEY, SHORTLIST_RULE),
            ]
            shortlist_record = {
                "schema": "vocabulary-shortlist-v1",
                "rule": SHORTLIST_RULE,
                "ranking_policy": ranking_policy,
                "size": resolved_size,
                "rows": len(tokens),
                "train_mixture_sha256": corpus_sha256,
                "train_mixture": file_ref(corpus_path),
                "train_labels": total_labels,
                "distinct_train_labels": distinct_labels,
                "label_coverage": coverage,
                "tokens_sha256": tokens_sha,
            }

        head_rows = cast(PayloadBytes, np.ascontiguousarray(cast(PayloadBytes, head.data))).reshape(
            rows, -1
        )

        target_info: Record | None = None
        target_keys: list[tuple[str, object]] = []
        if target_path is not None:
            in_sl = set(tokens)
            extras: list[int] = []
            if mask_id not in in_sl:
                extras.append(mask_id)
            for candidate in range(rows):
                if candidate not in in_sl and candidate != mask_id:
                    extras.append(candidate)
                    break
            check_ids = [*tokens, *extras]
            check_rows = cast(
                PayloadBytes,
                np.ascontiguousarray(head_rows[np.asarray(check_ids, dtype=np.int64)]),
            )
            target_info = _check_target_and_rows(
                source,
                target_path,
                n_embd,
                rows,
                tokens,
                mask_id,
                expected_q4k_rows=check_rows,
                expected_row_ids=check_ids,
                quantizer_path=quantizer_path,
            )
            target_keys.append((SHORTLIST_SOURCE_KEY, string(target_info["source"])))
            if target_info["quantizer_sha256"] is not None:
                target_keys.append(
                    (SHORTLIST_QUANTIZER_KEY, string(target_info["quantizer_sha256"]))
                )
            target_keys.append((SHORTLIST_TARGET_TABLE_KEY, string(target_info["target_table"])))
            shortlist_record["target_verification"] = target_info

        output_dir.mkdir(parents=True, exist_ok=True)
        sidecar_path = atomic_write_bytes(output_dir / "shortlist.i32", payload)
        record_path = write_json(output_dir / "shortlist.json", shortlist_record)

        file_bytes: dict[str, int] = {"export": export_path.stat().st_size}
        result: Record = {
            "schema": "vocabulary-shortlist-v1",
            "mode": "frozen" if shortlist_i32 is not None else "corpus",
            "is_wsp": is_wsp,
            "export": file_ref(export_path),
            "config_hash": config_hash,
            "sidecar": file_ref(sidecar_path),
            "record": file_ref(record_path),
            "rows": len(tokens),
            "tokens_sha256": tokens_sha,
            "distinct_train_labels": distinct_labels,
            "label_coverage": coverage,
            "file_bytes": file_bytes,
        }
        if ranking_policy is not None:
            result["ranking_policy"] = ranking_policy
        if target_info is not None:
            result["target_verification"] = target_info

        if full:
            shortlist_gguf = output_dir / "drafter-shortlist.gguf"
            _write_variant(shortlist_gguf, source, keys, {})
            file_bytes["drafter_shortlist"] = shortlist_gguf.stat().st_size
            result["drafter"] = file_ref(shortlist_gguf)

        if rows_only:
            selected = cast(
                PayloadBytes, np.ascontiguousarray(head_rows[np.asarray(tokens, dtype=np.int64)])
            )
            rows_only_gguf = output_dir / "drafter-shortlist-only.gguf"
            _write_variant(
                rows_only_gguf,
                source,
                [*keys, (ROWS_ONLY_KEY, True), *target_keys],
                {"output.weight": (ROWS_TENSOR, selected, "Q4_K")},
                frozenset({"output.weight"}),
            )
            readback = _verify_rows_only(rows_only_gguf, tokens, head_rows)
            file_bytes["drafter_shortlist_only"] = rows_only_gguf.stat().st_size
            result["rows_only"] = {
                "drafter": file_ref(rows_only_gguf),
                "rows": len(tokens),
                "rows_tensor": ROWS_TENSOR,
                "row_bytes": int(head_rows.shape[1]),
                "rows_bytes": int(selected.size),
                "full_table_bytes": int(head_rows.size),
                "readback": readback,
            }

        if derived:
            derived_gguf = output_dir / "drafter-shortlist-derived.gguf"
            _write_variant(
                derived_gguf,
                source,
                [
                    *keys,
                    (ROWS_ONLY_KEY, True),
                    *target_keys,
                    (DERIVED_KEY, quant_type("Q4_K").value),
                ],
                {},
                frozenset({"output.weight"}),
            )
            _verify_derived(derived_gguf, tokens)
            file_bytes["drafter_shortlist_derived"] = derived_gguf.stat().st_size
            result["derived"] = {
                "drafter": file_ref(derived_gguf),
                "derived_type": "Q4_K",
                "target_table": target_info["target_table"] if target_info is not None else None,
            }
    return result
