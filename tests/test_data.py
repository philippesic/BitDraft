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


def _capture_meta(
    tokens: list[int],
    prompt_tokens: int,
    positions: list[int],
    labels: list[int],
    eog_ids: list[int],
    policy: str = "full15",
    spans: list[list[int]] | None = None,
    replay: bool = False,
) -> Record:
    meta: Record = {
        "input_tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "logit_positions": positions,
        "greedy_ids": labels,
        "eog_ids": eog_ids,
        "window_policy": policy,
    }
    if spans is not None:
        meta["supervised_spans"] = spans
    if replay:
        meta["replay"] = {"chunk": 4}
    return meta


def test_capture_supervision_policies_eog_and_positions() -> None:
    tokens = [
        10,
        99,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        99,
        30,
    ]
    positions = list(range(3, 20))
    labels = tokens[4:21]
    meta = _capture_meta(tokens, prompt_tokens=4, positions=positions, labels=labels, eog_ids=[99])

    full = capture_supervision("rec-1", meta, min_labels=15, allow_tails=False)
    assert [w.anchor for w in full] == [3, 4, 5]
    assert all(len(w.labels) == 15 for w in full)
    assert position_count(full) == 17
    assert position_count([w.anchor for w in full], [len(w.labels) for w in full]) == 17

    min3 = capture_supervision("rec-1", meta, min_labels=3, allow_tails=False)
    assert [w.anchor for w in min3] == list(range(3, 18))
    assert len(min3[-1].labels) == 3

    tails = capture_supervision("rec-1", meta, min_labels=15, allow_tails=True)
    assert [w.anchor for w in tails] == list(range(3, 20))
    assert len(tails[-1].labels) == 1
    assert position_count(tails) == 17

    bad_eog = _capture_meta(
        tokens,
        prompt_tokens=4,
        positions=positions,
        labels=[99, *labels[1:]],
        eog_ids=[99],
    )
    with pytest.raises(ValueError, match="post-EOG"):
        capture_supervision("rec-1", bad_eog)

    with pytest.raises(ValueError):
        position_count([3, 4], [15])
    with pytest.raises(ValueError):
        position_count([3], [16])


def test_capture_supervision_spans_and_disagreement_cutoff() -> None:
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    positions = [1, 2, 3, 4, 6, 7, 8]
    labels = [3, 4, 99, 6, 8, 999, 10]
    meta = _capture_meta(
        tokens,
        prompt_tokens=2,
        positions=positions,
        labels=labels,
        eog_ids=[99],
        spans=[[1, 4], [6, 8]],
    )
    windows = capture_supervision("span-1", meta, min_labels=2, allow_tails=False)
    assert windows == [
        Window(1, (3, 4, 99)),
        Window(2, (4, 99)),
        Window(6, (8, 999)),
    ]

    replay_meta = _capture_meta(
        tokens,
        prompt_tokens=2,
        positions=[7, 8, 9],
        labels=[9, 10, 11],
        eog_ids=[99],
        spans=[[7, 9]],
        replay=True,
    )
    replay_windows = capture_supervision("span-2", replay_meta, min_labels=1, allow_tails=False)
    assert replay_windows == [
        Window(7, (9, 10, 11)),
        Window(8, (10, 11)),
        Window(9, (11,)),
    ]


def test_check_train_record_refusals() -> None:
    valid: Record = {
        "id": "rec-ok",
        "group": "grp-ok",
        "role": "train",
        "ancestry": "verified",
        "aliases": ["alias-1"],
    }
    check_train_record(valid)
    for bad in (
        valid | {"role": "dev"},
        valid | {"ancestry": "unknown"},
        valid | {"id": "heldout24"},
        valid | {"group": "heldout24"},
        valid | {"aliases": ["heldout24"]},
        valid | {"aliases": ["secret-dev"]},
    ):
        with pytest.raises(ValueError):
            check_train_record(bad, protected=frozenset({"secret-dev"}))


def test_conventions_apply_all_modes() -> None:
    tools: list[Record] = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find value.",
                "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
            },
        }
    ]
    messages: list[Record] = [
        {"role": "user", "content": "Get alpha."},
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"key":"alpha"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "42"},
        {"role": "tool", "tool_call_id": "c2", "content": "43"},
    ]
    native_msgs, native_tools = apply("native", messages, tools)
    assert native_msgs == messages and native_tools == tools

    for mode, call_marker, result_marker in (
        ("json", "<tool_call>", "<tool_response>"),
        ("markdown", "```json", "Tool result:"),
        ("react", "Action: lookup", "Observation: 42"),
    ):
        rendered, remaining = apply(mode, messages, tools)
        assert remaining == []
        assert rendered[0]["role"] == "system"
        assert "lookup" in str(rendered[0]["content"])
        assert call_marker in str(rendered[2]["content"])
        assert rendered[3]["role"] == "user"
        assert result_marker in str(rendered[3]["content"])
        assert "43" in str(rendered[3]["content"])

    with pytest.raises(ValueError):
        apply("xml", messages, tools)


def test_protection_shingles_sensitive_and_roles() -> None:
    snippet = "def solve_problem(items, limit):\n    total = 0\n    for idx, val in enumerate(items):\n        if val > limit:\n            total += val * idx\n    return total\n"
    index = ProtectedCode([snippet])
    assert index.matches("x = 1\n" + snippet + "y = 2\n")
    assert not index.matches("def unrelated_helper(a, b):\n    return a + b\n")

    assert sensitive_field({"arguments": {"email": "alice@example.com"}})
    assert sensitive_field(["ok", "token sk-1234567890abcdef123456"])
    assert sensitive_field("-----BEGIN " + "RSA PRIVATE KEY-----")
    assert not sensitive_field({"arguments": {"path": "src/app.py", "count": 3}})

    oh_system: Record = {
        "source": "swe-rebench",
        "messages": [{"role": "system", "content": "Contact openhands@all-hands.dev"}],
        "tools": [],
    }
    assert not sensitive_text(oh_system)
    assert sensitive_text(
        {
            "source": "swe-rebench",
            "messages": [{"role": "user", "content": "Contact openhands@all-hands.dev"}],
            "tools": [],
        }
    )
    assert sensitive_text(oh_system | {"source": "hermes"})
    assert sensitive_text(
        {
            "source": "swe-rebench",
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "send", "arguments": {"to": "a@b.org"}}}],
                }
            ],
            "tools": [],
        }
    )

    tool_a: Record = {"type": "function", "function": {"name": "alpha"}}
    tool_b: Record = {"type": "function", "function": {"name": "beta"}}
    fam_ab = tool_families([tool_a, tool_b])
    fam_ba = tool_families([tool_b, tool_a])
    assert fam_ab == fam_ba
    assert fam_ab[0].startswith("tool-schema:")
    assert len(fam_ab) == 3

    roles: dict[str, str] = {}
    row_train: Record = {
        "id": "t1",
        "group": "g1",
        "source": "hermes",
        "source_key": "k1",
        "role": "train",
        "convention": "native",
        "split": fam_ab[0],
        "aliases": fam_ab,
        "tools": [tool_a, tool_b],
        "messages": [{"role": "user", "content": "hi"}],
        "token_sha256": canonical_identity({"tokens": [1, 2]}),
    }
    bind_bank_role(row_train, roles)
    row_dev_conflict = row_train | {
        "id": "d1",
        "group": "g2",
        "source_key": "k2",
        "role": "dev",
        "token_sha256": canonical_identity({"tokens": [3, 4]}),
    }
    with pytest.raises(ValueError, match="crosses TRAIN and DEV"):
        bind_bank_role(row_dev_conflict, roles)
    with pytest.raises(ValueError, match="tool"):
        bind_bank_role(row_train | {"aliases": [fam_ab[0]]}, {})


def test_sources_tools_and_oasst2_pii() -> None:
    valid_sys = '<tools>\n{"name": "calc", "parameters": {}}\n{"type": "function", "function": {"name": "echo"}}\n</tools>'
    parsed = tools_from_system(valid_sys)
    assert len(parsed) == 2
    assert tools_from_system('Functions: [{"name": "solo"}]') == [
        {"type": "function", "function": {"name": "solo"}}
    ]
    for bad_sys in (
        '<tools>{"name": "a"}</tools><tools>{"name": "b"}</tools>',
        '<tools>{"name": "a"}',
        '<tools>{"name": "a", "name": "b"}</tools>',
        '<tools>{"name": "a", "x": NaN}</tools>',
        '<tools>[{"name": "a"}, {"name": "a"}]</tools>',
        '<tools>[{"name": " "}]</tools>',
        '<tools>[{"type": "other", "function": {"name": "a"}}]</tools>',
        'prefix {"x": 1} [{"name": "a"}]',
    ):
        assert tools_from_system(bad_sys) == []

    token = OASST2_AMBIGUOUS_PII.set(0)
    try:
        assert not oasst2_flagged({"labels": {"pii": 0.0}, "detoxify": {"toxicity": 0.1}})
        assert OASST2_AMBIGUOUS_PII.get() == 0
        assert oasst2_flagged({"labels": {"pii": {"value": None}}})
        assert OASST2_AMBIGUOUS_PII.get() == 1
        assert oasst2_flagged({"labels": {"name": ["pii", "spam"], "value": [0.0]}})
        assert OASST2_AMBIGUOUS_PII.get() == 2
        assert oasst2_flagged({"labels": {"pii": 0.25}})
        assert oasst2_flagged({"detoxify": {"toxicity": 0.8}})
    finally:
        OASST2_AMBIGUOUS_PII.reset(token)


def test_streams_shards_and_answer_tokens(tmp_path: Path) -> None:
    binding = shard_binding({"schema": "bank-writing-v1", "seed": 8101}, ["a", "b"])
    assert binding == shard_binding({"seed": 8101, "schema": "bank-writing-v1"}, ["a", "b"])
    shard = tmp_path / "streams-00000.json"
    publish_shard(shard, b'{"records":[]}\n', binding)
    verified = verified_shard(shard, binding)
    assert verified["bytes"] == len(b'{"records":[]}\n')

    with pytest.raises(ValueError):
        verified_shard(shard, shard_binding({"seed": 8102}, ["a", "b"]))
    shard.write_bytes(b'{"records":[1]}\n')
    with pytest.raises(ValueError):
        verified_shard(shard, binding)
    shard.with_suffix(".receipt").unlink()
    with pytest.raises(ValueError, match="receipt"):
        verified_shard(shard, binding)

    eog = frozenset({99})
    assert answer_tokens({"tokens": [4, 5, 99], "stop_type": "eos"}, eog, cap=5) == ((4, 5), True)
    assert answer_tokens(
        {"tokens": [4, 5], "stop_type": "eos", "tokens_predicted": 3}, eog, cap=5
    ) == ((4, 5), True)
    assert answer_tokens({"tokens": [4, 5, 6], "stop_type": "limit"}, eog, cap=3) == (
        (4, 5, 6),
        False,
    )
    bad_responses: tuple[Record, ...] = (
        {"tokens": [4, 99, 5], "stop_type": "eos"},
        {"tokens": [4, 5], "stop_type": "limit"},
        {"tokens": [4, 5, 99], "stop_type": "limit"},
        {"tokens": [4, 5], "stop_type": "eos", "truncated": True},
        {"tokens": [4, 5], "stop_type": "stop"},
    )
    for bad_resp in bad_responses:
        with pytest.raises(ValueError):
            answer_tokens(bad_resp, eog, cap=3)
