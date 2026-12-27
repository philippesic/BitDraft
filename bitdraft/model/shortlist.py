from pathlib import Path
from typing import cast

import numpy as np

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
from bitdraft.model.export import ExportTensor, stream_gguf
from bitdraft.model.weights import (
    NativeArray,
    PayloadBytes,
    Reader,
    TensorRecord,
    gguf_api,
    quant_type,
)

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


def _supervised_positions(metadata: Record) -> dict[int, int]:
    tokens = tuple(integer(v) for v in sequence(metadata["input_tokens"]))
    positions = tuple(integer(v) for v in sequence(metadata["logit_positions"]))
    labels = tuple(integer(v) for v in sequence(metadata["greedy_ids"]))
    eog = frozenset(integer(v) for v in sequence(metadata["eog_ids"]))
    policy = string(metadata.get("window_policy", "full15"))
    if policy not in ("full15", "up-to-15"):
        raise ValueError("unsupported supervision policy: " + policy)
    if len(positions) != len(labels) or positions != tuple(sorted(set(positions))):
        raise ValueError("capture positions are not unique and ordered")
    if any(v < 0 for v in (*tokens, *labels)):
        raise ValueError("invalid token identity")
    mapping = dict(zip(positions, labels, strict=True))
    result: dict[int, int] = {}
    if "supervised_spans" in metadata:
        open_end = "replay" in metadata
        spans: list[tuple[int, int]] = []
        previous = -1
        for value in sequence(metadata["supervised_spans"]):
            first, last = (integer(item) for item in sequence(value))
            if not previous < first <= last or last + (0 if open_end else 1) >= len(tokens):
                raise ValueError("supervised spans must be ordered inside the sequence")
            previous = last
            spans.append((first, last))
        if positions != tuple(pos for first, last in spans for pos in range(first, last + 1)):
            raise ValueError("logit positions must cover supervised spans exactly")
        for first, last in spans:
            follows = [
                mapping[pos] == tokens[pos + 1] and mapping[pos] not in eog
                for pos in range(first, last)
            ]
            for anchor in range(first, last + 1):
                end = anchor
                while end - anchor < 14 and end < last and follows[end - first]:
                    end += 1
                length = end - anchor + 1
                if length == 15 or policy == "up-to-15":
                    for offset in range(length):
                        result[anchor + 1 + offset] = mapping[anchor + offset]
        return result
    if any(value in eog for value in labels[:-1]):
        raise ValueError("post-EOG label exposure")
    prompt_tokens = integer(metadata["prompt_tokens"])
    stop = (
        next((i for i in range(prompt_tokens, len(tokens)) if tokens[i] in eog), len(tokens))
        if eog
        else len(tokens)
    )
    for anchor in positions:
        if anchor < max(0, prompt_tokens - 1) or anchor >= stop:
            continue
        chain: list[int] = []
        for offset in range(15):
            pos = anchor + offset
            if pos >= stop or pos not in mapping:
                break
            chain.append(mapping[pos])
        if len(chain) == 15 or (policy == "up-to-15" and chain):
            for offset, token in enumerate(chain):
                result[anchor + 1 + offset] = token
    return result


def _corpus_sources(corpus_path: Path) -> list[tuple[Path, Record]]:
    raw = read_json(corpus_path)
    schema = raw.get("schema")
    if isinstance(schema, str) and schema in MIXTURE_COMPONENTS:
        kind = MIXTURE_COMPONENTS[schema]
        root, target = corpus_path.resolve().parent, raw.get("target_sha256")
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
            sources.append((source_path, corpus))
        return sources
    if schema in (1, "fused-corpus-v1") or "records" in raw:
        return [(corpus_path.resolve(), raw)]
    raise ValueError("label frequencies require a corpus or mixture manifest")


def label_frequencies(corpus_path: Path) -> list[tuple[int, int]]:
    counts: dict[int, int] = {}
    for source_path, corpus in _corpus_sources(corpus_path):
        protected = frozenset(
            {"heldout24", *(string(v).strip() for v in sequence(corpus.get("protected", [])))}
        )
        root = source_path.parent
        for item in sequence(corpus["records"]):
            row = record(item)
            if row.get("role") != "train":
                raise ValueError("label frequencies require TRAIN records only")
            names = [string(row["id"]).strip()]
            if row.get("group") is not None:
                names.append(string(row["group"]).strip())
            if "aliases" in row:
                names.extend(string(v).strip() for v in sequence(row["aliases"]))
            if any(name in protected or "heldout24" in name.lower() for name in names):
                raise ValueError("protected or heldout24 record refused in label frequencies")
            metadata = read_json(resolve_ref(row["metadata"], root, verify=True))
            for token in _supervised_positions(metadata).values():
                counts[token] = counts.get(token, 0) + 1
    return [(token, counts[token]) for _, token in sorted((-c, t) for t, c in counts.items())]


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
    freqs = label_frequencies(corpus_path)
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
