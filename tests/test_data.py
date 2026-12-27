from pathlib import Path

import pytest

from bitdraft.data.conventions import apply
from bitdraft.data.protection import (
    ProtectedCode,
    bind_bank_role,
    canonical_identity,
    sensitive_field,
    sensitive_text,
    tool_families,
)
from bitdraft.data.sources import OASST2_AMBIGUOUS_PII, oasst2_flagged, tools_from_system
from bitdraft.data.streams import answer_tokens, publish_shard, shard_binding, verified_shard
from bitdraft.io import Record
from bitdraft.train.dataset import Window, capture_supervision, check_train_record, position_count


def _meta(
    tokens: list[int],
    prompt_tokens: int,
    positions: list[int],
    labels: list[int],
    spans: list[list[int]] | None = None,
) -> Record:
    meta: Record = {
        "input_tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "logit_positions": positions,
        "greedy_ids": labels,
        "eog_ids": [99],
        "window_policy": "full15",
    }
    if spans is not None:
        meta["supervised_spans"] = spans
    return meta


def test_capture_supervision_policies_eog_and_positions() -> None:
    tokens: list[int] = [10, 99, 12, 13, *range(14, 30), 99, 30]
    positions = list(range(3, 20))
    labels = tokens[4:21]
    meta = _meta(tokens, 4, positions, labels)

    full = capture_supervision("r1", meta, min_labels=15, allow_tails=False)
    assert [w.anchor for w in full] == [3, 4, 5] and position_count(full) == 17
    min3 = capture_supervision("r1", meta, min_labels=3, allow_tails=False)
    assert [w.anchor for w in min3] == list(range(3, 18)) and len(min3[-1].labels) == 3
    tails = capture_supervision("r1", meta, min_labels=15, allow_tails=True)
    assert [w.anchor for w in tails] == list(range(3, 20)) and len(tails[-1].labels) == 1
    with pytest.raises(ValueError, match="post-EOG"):
        capture_supervision("r1", _meta(tokens, 4, positions, [99, *labels[1:]]))


def test_capture_supervision_spans_and_disagreement_cutoff() -> None:
    meta = _meta(
        list(range(1, 11)),
        2,
        [1, 2, 3, 4, 6, 7, 8],
        [3, 4, 99, 6, 8, 999, 10],
        spans=[[1, 4], [6, 8]],
    )
    assert capture_supervision("s1", meta, min_labels=2) == [
        Window(1, (3, 4, 99)),
        Window(2, (4, 99)),
        Window(6, (8, 999)),
    ]


def test_check_train_record_refusals() -> None:
    valid: Record = {
        "id": "rec-ok",
        "group": "grp-ok",
        "role": "train",
        "ancestry": "verified",
        "aliases": ["a1"],
    }
    check_train_record(valid)
    for bad in (
        valid | {"role": "dev"},
        valid | {"ancestry": "unknown"},
        valid | {"aliases": ["heldout24"]},
        valid | {"aliases": ["secret-dev"]},
    ):
        with pytest.raises(ValueError):
            check_train_record(bad, protected=frozenset({"secret-dev"}))


def test_conventions_apply_all_modes() -> None:
    tools: list[Record] = [
        {
            "type": "function",
            "function": {"name": "lookup", "description": "Find.", "parameters": {}},
        }
    ]
    messages: list[Record] = [
        {"role": "user", "content": "Get alpha."},
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "42"},
    ]
    assert apply("native", messages, tools) == (messages, tools)
    for mode, marker in (
        ("json", "<tool_call>"),
        ("markdown", "```json"),
        ("react", "Action: lookup"),
    ):
        rendered, remaining = apply(mode, messages, tools)
        assert remaining == [] and marker in str(rendered[2]["content"])
    with pytest.raises(ValueError):
        apply("xml", messages, tools)


def test_protection_shingles_sensitive_and_roles() -> None:
    snippet = "def solve_problem(items, limit):\n    total = 0\n    for idx, val in enumerate(items):\n        if val > limit:\n            total += val * idx\n    return total\n"
    index = ProtectedCode([snippet])
    assert index.matches("x = 1\n" + snippet) and not index.matches(
        "def other(a, b):\n    return a\n"
    )
    assert sensitive_field({"arguments": {"email": "alice@example.com"}})
    assert sensitive_field("-----BEGIN " + "RSA PRIVATE KEY-----")
    assert not sensitive_field({"arguments": {"path": "src/app.py"}})

    oh_sys: Record = {
        "source": "swe-rebench",
        "messages": [{"role": "system", "content": "Contact openhands@all-hands.dev"}],
        "tools": [],
    }
    assert not sensitive_text(oh_sys)
    assert sensitive_text(oh_sys | {"source": "hermes"})
    assert sensitive_text(
        {
            "source": "swe-rebench",
            "messages": [{"role": "user", "content": "Contact openhands@all-hands.dev"}],
            "tools": [],
        }
    )

    fam = tool_families([{"type": "function", "function": {"name": "alpha"}}])
    roles: dict[str, str] = {}
    row: Record = {
        "id": "t1",
        "group": "g1",
        "source": "hermes",
        "source_key": "k1",
        "role": "train",
        "convention": "native",
        "split": fam[0],
        "aliases": fam,
        "tools": [{"type": "function", "function": {"name": "alpha"}}],
        "messages": [{"role": "user", "content": "hi"}],
        "token_sha256": canonical_identity({"tokens": [1, 2]}),
    }
    bind_bank_role(row, roles)
    with pytest.raises(ValueError, match="crosses TRAIN and DEV"):
        bind_bank_role(
            row
            | {
                "id": "d1",
                "group": "g2",
                "source_key": "k2",
                "role": "dev",
                "token_sha256": canonical_identity({"tokens": [3]}),
            },
            roles,
        )


def test_sources_tools_and_oasst2_pii() -> None:
    assert len(tools_from_system('<tools>\n{"name": "calc"}\n{"name": "echo"}\n</tools>')) == 2
    for bad in (
        '<tools>{"name": "a"}</tools><tools>{"name": "b"}</tools>',
        '<tools>{"name": "a", "name": "b"}</tools>',
        '<tools>[{"name": "a"}, {"name": "a"}]</tools>',
    ):
        assert tools_from_system(bad) == []

    token = OASST2_AMBIGUOUS_PII.set(0)
    try:
        assert not oasst2_flagged({"labels": {"pii": 0.0}, "detoxify": {"toxicity": 0.1}})
        assert (
            oasst2_flagged({"labels": {"pii": {"value": None}}}) and OASST2_AMBIGUOUS_PII.get() == 1
        )
        assert oasst2_flagged({"detoxify": {"toxicity": 0.8}})
    finally:
        OASST2_AMBIGUOUS_PII.reset(token)


def test_streams_shards_and_answer_tokens(tmp_path: Path) -> None:
    binding = shard_binding({"schema": "bank-writing-v1", "seed": 8101}, ["a", "b"])
    shard = tmp_path / "streams-00000.json"
    publish_shard(shard, b'{"records":[]}\n', binding)
    assert verified_shard(shard, binding)["bytes"] == len(b'{"records":[]}\n')
    shard.write_bytes(b'{"records":[1]}\n')
    with pytest.raises(ValueError):
        verified_shard(shard, binding)

    eog = frozenset({99})
    assert answer_tokens({"tokens": [4, 5, 99], "stop_type": "eos"}, eog, cap=5) == ((4, 5), True)
    assert answer_tokens({"tokens": [4, 5, 6], "stop_type": "limit"}, eog, cap=3) == (
        (4, 5, 6),
        False,
    )
    bad_rows: tuple[Record, ...] = (
        {"tokens": [4, 99, 5], "stop_type": "eos"},
        {"tokens": [4, 5], "stop_type": "limit"},
    )
    for bad in bad_rows:
        with pytest.raises(ValueError):
            answer_tokens(bad, eog, cap=3)
