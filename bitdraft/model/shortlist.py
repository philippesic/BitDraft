from pathlib import Path
from typing import cast

import numpy as np

from bitdraft.config import MAXIMUM_SLOTS
from bitdraft.data.protection import has_heldout_identity, has_heldout_record_identity
from bitdraft.data.screen import ScreenGuard, capture_source
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    file_ref,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
    write_json,
)
from bitdraft.model.export import ExportTensor, stream_gguf
from bitdraft.model.weights import (
    NativeArray,
    PayloadBytes,
    Reader,
    TensorRecord,
    gguf_api,
    quant_type,
)
from bitdraft.supervision import prompt_identity, record_names, training_windows

SHORTLIST_KEY = "dflash.vocab_shortlist"
SHORTLIST_RULE = (
    "the N most frequent target tokens at distinct supervised positions of a TRAIN mixture, "
    "ties by token id, stored in ascending token order; the runtime adds every token of the "
    "request so far"
)
TIED_KEY = "dflash.component.tied"
ROWS_ONLY_KEY = SHORTLIST_KEY + ".rows_only"
ROWS_TENSOR = "token_embd.shortlist"
DERIVED_KEY = SHORTLIST_KEY + ".derived_type"
MIXTURE_COMPONENTS = {"corpus-mixture-v1": "corpus-v1", "fused-mixture-v1": "fused-corpus-v1"}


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


def _find_tensor(reader: Reader, name: str) -> TensorRecord:
    found = [tensor for tensor in reader.tensors if tensor.name == name]
    if len(found) != 1:
        raise ValueError("tensor missing or repeated: " + name)
    return found[0]


def _write_variant(
    output: Path,
    source: Reader,
    added: list[tuple[str, object]],
    inserted: dict[str, tuple[str, PayloadBytes, str]],
    dropped: frozenset[str] = frozenset(),
) -> None:
    writer = gguf_api().GGUFWriter(None, "dflash")
    overridden = {key for key, _ in added}
    for key, field in source.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key in overridden:
            continue
        if not field.types:
            raise ValueError("source metadata has no declared type: " + key)
        writer.add_key_value(
            key, field.contents(), field.types[0], field.types[-1] if len(field.types) > 1 else None
        )
    for key, value in added:
        if isinstance(value, bool):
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
    produced = gguf_api().GGUFReader(str(path))
    values = {key: field.contents() for key, field in produced.fields.items()}
    if (
        values.get(ROWS_ONLY_KEY) is not True
        or values.get(SHORTLIST_KEY) != list(tokens)
        or values.get(TIED_KEY) is not True
        or any(tensor.name == "output.weight" for tensor in produced.tensors)
    ):
        raise ValueError("shortlist-only file metadata or tensors differ")
    table = _find_tensor(produced, ROWS_TENSOR)
    width = int(head_rows.shape[1])
    if table.tensor_type.name != "Q4_K" or tuple(int(v) for v in table.shape) != (
        width // 144 * 256,
        len(tokens),
    ):
        raise ValueError("shortlist-only rows have wrong type or geometry")
    stored = cast(PayloadBytes, np.ascontiguousarray(cast(PayloadBytes, table.data))).reshape(
        len(tokens), width
    )
    rows_view = stored.data.cast("B")
    export_view = np.ascontiguousarray(head_rows).data.cast("B")
    for index, token in enumerate(tokens):
        if (
            rows_view[index * width : (index + 1) * width]
            != export_view[token * width : (token + 1) * width]
        ):
            raise ValueError(f"shortlist-only row {index} differs from export row {token}")
    return {
        "rows_compared": len(tokens),
        "byte_identical": True,
        "rows_sha256": sha256_bytes(bytes(rows_view)),
    }


def _verify_derived(path: Path, tokens: tuple[int, ...]) -> None:
    produced = gguf_api().GGUFReader(str(path))
    values = {key: field.contents() for key, field in produced.fields.items()}
    if (
        values.get(ROWS_ONLY_KEY) is not True
        or values.get(DERIVED_KEY) != quant_type("Q4_K").value
        or values.get(SHORTLIST_KEY) != list(tokens)
        or values.get(TIED_KEY) is not True
        or any(tensor.name in {"output.weight", ROWS_TENSOR} for tensor in produced.tensors)
    ):
        raise ValueError("derived shortlist file metadata or tensors differ")


def build_shortlist(
    export_path: Path,
    corpus_path: Path,
    output_dir: Path,
    size: int | None = 65536,
    rows_only: bool = True,
    derived: bool = False,
    min_labels: int | None = None,
    slots: int | None = None,
) -> Record:
    if size is not None and (type(size) is not int or size < 1):
        raise ValueError("shortlist size must be a positive integer or None")
    source = gguf_api().GGUFReader(str(export_path))
    config_field = source.fields.get("dflash.w1ax.config_hash")
    if config_field is None or SHORTLIST_KEY in source.fields:
        raise ValueError("export must be a W1_M export without an existing shortlist")
    config_hash = string(config_field.contents())
    tied_field = source.fields.get(TIED_KEY)
    head = _find_tensor(source, "output.weight")
    head_shape = tuple(int(v) for v in head.shape)
    if (
        head.tensor_type.name != "Q4_K"
        or len(head_shape) != 2
        or head_shape[0] % 256
        or tied_field is None
        or tied_field.contents() is not True
    ):
        raise ValueError("export must carry one tied Q4_K vocabulary table")
    rows = head_shape[1]
    freqs, ranking_policy = _label_frequencies_with_policy(
        corpus_path, min_labels=min_labels, slots=slots
    )
    if not freqs:
        raise ValueError("TRAIN corpus has no labels for a shortlist")
    chosen = freqs if size is None else freqs[:size]
    tokens = tuple(sorted(token for token, _ in chosen))
    if max(tokens) >= rows:
        raise ValueError("shortlist tokens exceed the vocabulary")
    total_labels = sum(count for _, count in freqs)
    coverage = sum(count for _, count in chosen) / total_labels if total_labels else None
    corpus_sha256 = sha256_file(corpus_path)
    payload = b"".join(token.to_bytes(4, "little", signed=True) for token in tokens)
    output_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = atomic_write_bytes(output_dir / "shortlist.i32", payload)
    record_path = write_json(
        output_dir / "shortlist.json",
        {
            "schema": "vocabulary-shortlist-v1",
            "rule": SHORTLIST_RULE,
            "ranking_policy": ranking_policy,
            "size": size,
            "rows": len(tokens),
            "train_mixture_sha256": corpus_sha256,
            "train_mixture": file_ref(corpus_path),
            "train_labels": total_labels,
            "distinct_train_labels": len(freqs),
            "label_coverage": coverage,
            "tokens_sha256": sha256_bytes(payload),
        },
    )
    keys: list[tuple[str, object]] = [
        (SHORTLIST_KEY, list(tokens)),
        (SHORTLIST_KEY + ".size", size or 0),
        (SHORTLIST_KEY + ".mixture", corpus_sha256),
        (SHORTLIST_KEY + ".rule", SHORTLIST_RULE),
    ]
    shortlist_gguf = output_dir / "drafter-shortlist.gguf"
    _write_variant(shortlist_gguf, source, keys, {})
    file_bytes: dict[str, int] = {
        "export": export_path.stat().st_size,
        "drafter_shortlist": shortlist_gguf.stat().st_size,
    }
    result: Record = {
        "schema": "vocabulary-shortlist-v1",
        "export": file_ref(export_path),
        "config_hash": config_hash,
        "sidecar": file_ref(sidecar_path),
        "record": file_ref(record_path),
        "drafter": file_ref(shortlist_gguf),
        "ranking_policy": ranking_policy,
        "rows": len(tokens),
        "distinct_train_labels": len(freqs),
        "label_coverage": coverage,
        "file_bytes": file_bytes,
    }
    head_rows = cast(PayloadBytes, np.ascontiguousarray(cast(PayloadBytes, head.data))).reshape(
        rows, -1
    )
    if rows_only:
        selected = cast(
            PayloadBytes, np.ascontiguousarray(head_rows[np.asarray(tokens, dtype=np.int64)])
        )
        rows_only_gguf = output_dir / "drafter-shortlist-only.gguf"
        _write_variant(
            rows_only_gguf,
            source,
            [*keys, (ROWS_ONLY_KEY, True)],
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
            [*keys, (ROWS_ONLY_KEY, True), (DERIVED_KEY, quant_type("Q4_K").value)],
            {},
            frozenset({"output.weight"}),
        )
        _verify_derived(derived_gguf, tokens)
        file_bytes["drafter_shortlist_derived"] = derived_gguf.stat().st_size
        result["derived"] = {"drafter": file_ref(derived_gguf), "derived_type": "Q4_K"}
    return result
