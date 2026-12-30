from dataclasses import dataclass

from bitdraft.io import Record, canonical_json, integer, sequence, sha256_bytes, string


def prompt_identity(metadata: Record) -> str:
    prompt = integer(metadata["prompt_tokens"])
    tokens = sequence(metadata["input_tokens"])
    if not 1 <= prompt <= len(tokens):
        raise ValueError("invalid prompt length")
    return sha256_bytes(canonical_json({"tokens": tokens[:prompt]})[:-1])


def record_names(row: Record) -> set[str]:
    return {
        string(row["id"]).strip(),
        *(
            string(row[key]).strip()
            for key in ("group", "source_key", "split", "token_sha256")
            if key in row
        ),
        *(string(v).strip() for v in sequence(row.get("aliases", []))),
    }


@dataclass(frozen=True)
class Window:
    anchor: int
    labels: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            type(self.anchor) is not int
            or self.anchor < 0
            or not isinstance(self.labels, tuple)
            or not 1 <= len(self.labels) <= 15
            or any(type(v) is not int or v < 0 for v in self.labels)
        ):
            raise ValueError("invalid supervision window")


def span_supervision(
    record_id: str,
    tokens: tuple[int, ...],
    spans: tuple[tuple[int, int], ...],
    positions: tuple[int, ...],
    labels: tuple[int, ...],
    eog: frozenset[int],
    min_labels: int = 15,
    open_end: bool = False,
) -> list[Window]:
    if not record_id.strip() or not spans:
        raise ValueError("record id and supervised spans required")
    if type(min_labels) is not int or not 1 <= min_labels <= 15:
        raise ValueError("min_labels must be between 1 and 15")
    previous = -1
    for first, last in spans:
        if not previous < first <= last or last + (0 if open_end else 1) >= len(tokens):
            raise ValueError("supervised spans must be ordered inside the sequence")
        previous = last
    if len(labels) != len(positions) or positions != tuple(
        position for first, last in spans for position in range(first, last + 1)
    ):
        raise ValueError("logit positions must cover the supervised spans exactly")
    if any(type(v) is not int or v < 0 for v in (*tokens, *labels)):
        raise ValueError("invalid token identity")
    selected: list[Window] = []
    offset = 0
    for first, last in spans:
        span_len = last - first + 1
        span_labels = labels[offset : offset + span_len]
        offset += span_len
        runs = [1] * span_len
        for i in range(span_len - 2, -1, -1):
            lbl = span_labels[i]
            if lbl == tokens[first + i + 1] and lbl not in eog:
                nxt = runs[i + 1] + 1
                runs[i] = 15 if nxt > 15 else nxt
        for i, length in enumerate(runs):
            if length >= min_labels:
                selected.append(Window(first + i, span_labels[i : i + length]))
    return selected


def capture_supervision(
    record_id: str,
    metadata: Record,
    min_labels: int = 15,
    allow_tails: bool = False,
    *,
    allow_legacy_fallback: bool = True,
) -> list[Window]:
    if not record_id.strip():
        raise ValueError("nonempty record_id required")
    if type(min_labels) is not int or not 1 <= min_labels <= 15:
        raise ValueError("min_labels must be between 1 and 15")
    tokens = tuple(integer(v) for v in sequence(metadata["input_tokens"]))
    positions = tuple(integer(v) for v in sequence(metadata["logit_positions"]))
    labels = tuple(integer(v) for v in sequence(metadata["greedy_ids"]))
    eog = frozenset(integer(v) for v in sequence(metadata["eog_ids"]))
    policy = string(metadata.get("window_policy", "full15"))
    if policy not in ("full15", "up-to-15"):
        raise ValueError("explicit supported supervision policy required")
    effective_min = (
        1
        if allow_tails or (allow_legacy_fallback and policy == "up-to-15" and min_labels == 15)
        else min_labels
    )
    prompt_tokens = integer(metadata["prompt_tokens"])
    if not 1 <= prompt_tokens <= len(tokens):
        raise ValueError("invalid prompt length")
    if "supervised_spans" in metadata:
        spans: list[tuple[int, int]] = []
        for value in sequence(metadata["supervised_spans"]):
            first, last = (integer(item) for item in sequence(value))
            spans.append((first, last))
        if not spans or spans[0][0] != prompt_tokens - 1:
            raise ValueError("supervised spans disagree with prompt length")
        return span_supervision(
            record_id,
            tokens,
            tuple(spans),
            positions,
            labels,
            eog,
            min_labels=effective_min,
            open_end="replay" in metadata,
        )
    if len(positions) != len(labels) or positions != tuple(sorted(set(positions))):
        raise ValueError("capture positions are not unique and ordered")
    if any(type(p) is not int or not 0 <= p < len(tokens) for p in positions):
        raise ValueError("capture position outside next-token range")
    if any(type(v) is not int or v < 0 for v in (*tokens, *labels)):
        raise ValueError("invalid token identity")
    if any(value in eog for value in labels[:-1]):
        raise ValueError("post-EOG label exposure")
    stop = next((i for i in range(prompt_tokens, len(tokens)) if tokens[i] in eog), len(tokens))
    mapping = dict(zip(positions, labels, strict=True))
    selected: list[Window] = []
    for anchor in positions:
        if anchor < max(0, prompt_tokens - 1) or anchor >= stop:
            continue
        available: list[int] = []
        for offset in range(15):
            position = anchor + offset
            if position >= stop or position not in mapping:
                break
            available.append(mapping[position])
            if position + 1 == len(tokens) or mapping[position] != tokens[position + 1]:
                break
        if len(available) >= effective_min:
            selected.append(Window(anchor, tuple(available)))
    return selected


def training_windows(
    row: Record, metadata: Record, min_labels: int, allow_tails: bool
) -> list[Window]:
    windows = capture_supervision(string(row["id"]), metadata, min_labels, allow_tails)
    if "matched_anchors" not in row:
        return windows
    if min_labels != 3 or allow_tails or "screen" not in row:
        raise ValueError("matched anchors require screened min3 supervision")
    wanted = [integer(v) for v in sequence(row["matched_anchors"])]
    chosen = set(wanted)
    selected = [w for w in windows if w.anchor in chosen]
    if not selected or wanted != [w.anchor for w in selected]:
        raise ValueError("matched anchors must be ordered unique eligible positions")
    return selected
