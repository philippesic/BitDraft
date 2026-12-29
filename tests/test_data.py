import gzip
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bitdraft.data.bank import finalize
from bitdraft.data.conventions import apply
from bitdraft.data.protection import (
    ProtectedCode,
    bind_bank_role,
    canonical_identity,
    sensitive_field,
    sensitive_text,
    tool_families,
)
from bitdraft.data.sources import (
    COMPANIONS,
    OASST2_AMBIGUOUS_PII,
    TRAINING_FILES,
    oasst2_flagged,
    oasst2_trees,
    oasst_training,
    reviewed_branches,
    swe_rebench,
    swe_rebench_training,
    tools_from_system,
)
from bitdraft.data.streams import answer_tokens, publish_shard, shard_binding, verified_shard
from bitdraft.data.tokenizer import Tokenizer
from bitdraft.io import Record, record, sequence, sha256_file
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
        for blocked in (
            "spam",
            "hate_speech",
            "sexual_content",
            "not_appropriate",
            "lang_mismatch",
        ):
            assert oasst2_flagged({"labels": {blocked: {"value": 0.25, "count": 2}}})
            assert oasst2_flagged({"labels": {"name": [blocked], "value": [0.25]}})
            assert not oasst2_flagged({"labels": {blocked: {"value": 0.0, "count": 2}}})
        for likert in ("toxicity", "violence"):
            assert oasst2_flagged({"labels": {likert: {"value": 0.6, "count": 2}}})
            assert oasst2_flagged({"labels": {"name": [likert], "value": [0.6]}})
            assert not oasst2_flagged({"labels": {likert: {"value": 0.5, "count": 2}}})
    finally:
        OASST2_AMBIGUOUS_PII.reset(token)


def test_oasst2_consensus_and_swe_history_native(
    tmp_path: Path, fake_tokenizer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _node(
        msg_id: str,
        role: str,
        parent_id: str | None,
        text: str,
        *,
        pii_count: int = 2,
        fails_task: float = 0.0,
        review_result: bool = True,
        deleted: bool = False,
        rank: int | None = None,
        replies: list[Record] | None = None,
    ) -> Record:
        node: Record = {
            "message_id": msg_id,
            "parent_id": parent_id,
            "role": role,
            "text": text,
            "lang": "en",
            "synthetic": False,
            "model_name": None,
            "review_result": review_result,
            "deleted": deleted,
            "labels": {
                "pii": {"value": 0.0, "count": pii_count},
                "fails_task": {"value": fails_task, "count": 2},
            },
            "replies": replies or [],
        }
        if rank is not None:
            node["rank"] = rank
        return node

    trees_gz = tmp_path / "oasst2.jsonl.gz"
    good_tree = {
        "message_tree_id": "t-good",
        "prompt": _node(
            "p-good",
            "prompter",
            None,
            "Explain sorting stability briefly.",
            replies=[
                _node(
                    "a-good",
                    "assistant",
                    "p-good",
                    "Stable sorts preserve relative order of equal keys.",
                    rank=0,
                    replies=[
                        _node(
                            "u-good",
                            "prompter",
                            "a-good",
                            "Give one example algorithm.",
                        ),
                        _node(
                            "u-fail",
                            "prompter",
                            "a-good",
                            "Bad follow-up with fails_task.",
                            fails_task=0.5,
                        ),
                        _node(
                            "u-one-pii",
                            "prompter",
                            "a-good",
                            "Single-annotator PII follow-up.",
                            pii_count=1,
                        ),
                    ],
                )
            ],
        ),
    }
    weak_root = {
        "message_tree_id": "t-weak",
        "prompt": _node("p-weak", "prompter", None, "Single-annotator root.", pii_count=1),
    }
    unreviewed = {
        "message_tree_id": "t-unrev",
        "prompt": _node("p-unrev", "prompter", None, "Unreviewed root.", review_result=False),
    }
    with gzip.open(trees_gz, "wt", encoding="utf-8") as sink:
        for tree in (good_tree, weak_root, unreviewed):
            sink.write(json.dumps(tree) + "\n")
    train_pq = tmp_path / "train.parquet"
    pq.write_table(
        pa.table(
            {
                "message_id": [
                    "p-good",
                    "a-good",
                    "u-good",
                    "u-fail",
                    "u-one-pii",
                    "p-weak",
                    "p-unrev",
                ],
                "message_tree_id": [
                    "t-good",
                    "t-good",
                    "t-good",
                    "t-good",
                    "t-good",
                    "t-weak",
                    "t-unrev",
                ],
            }
        ),
        train_pq,
    )

    single = list(oasst2_trees(trees_gz))
    assert [r["source_key"] for r in single] == ["t-good"]
    trained = list(oasst_training(trees_gz))
    assert [r["source_key"] for r in trained] == ["t-good"]
    monkeypatch.setitem(TRAINING_FILES["oasst2-trees"], sha256_file(trees_gz), trees_gz.name)
    monkeypatch.setitem(COMPANIONS, "oasst2-trees", ("train.parquet", sha256_file(train_pq)))
    branches = list(reviewed_branches(trees_gz, {"t-good": trained[0]}))
    assert [[record(m)["content"] for m in sequence(r["messages"])] for r in branches] == [
        [
            "Explain sorting stability briefly.",
            "Stable sorts preserve relative order of equal keys.",
            "Give one example algorithm.",
        ]
    ]

    swe_path = tmp_path / "swe.parquet"
    sys_text = "System instructions. " + ("x" * 9000)
    tool_def = [
        {
            "type": "function",
            "function": {"name": "bash", "description": "Run.", "parameters": {}},
        }
    ]
    (tmp_path / "tools.json").write_text(json.dumps(tool_def), encoding="utf-8")
    traj_open_only = [
        {"role": "system", "content": sys_text, "tool_calls": None, "tool_call_id": None},
        {"role": "user", "content": "Fix bug A in repo.", "tool_calls": None, "tool_call_id": None},
        {
            "role": "assistant",
            "content": "Opening reply.",
            "tool_calls": None,
            "tool_call_id": None,
        },
    ]
    traj_with_hist = [
        {"role": "system", "content": sys_text, "tool_calls": None, "tool_call_id": None},
        {"role": "user", "content": "Fix bug B in repo.", "tool_calls": None, "tool_call_id": None},
        {
            "role": "assistant",
            "content": "Checking file.",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
            ],
            "tool_call_id": None,
        },
        {"role": "tool", "content": "ok", "tool_calls": None, "tool_call_id": "c1"},
        {
            "role": "user",
            "content": "Now write the patch.",
            "tool_calls": None,
            "tool_call_id": None,
        },
        {"role": "assistant", "content": "Patching now.", "tool_calls": None, "tool_call_id": None},
    ]
    pq.write_table(
        pa.table(
            {
                "instance_id": ["inst-open", "inst-hist"],
                "trajectory_id": ["tr-open", "tr-hist"],
                "resolved": [True, True],
                "repo": ["org/repo-a", "org/repo-b"],
                "trajectory": [traj_open_only, traj_with_hist],
            }
        ),
        swe_path,
    )
    eval_rows = list(swe_rebench(swe_path))
    train_rows = list(swe_rebench_training(swe_path))
    assert len(eval_rows) == 2
    assert len(train_rows) == 1
    assert train_rows[0]["source_key"] == "inst-hist"
    assert len(sequence(train_rows[0]["messages"])) > 2

    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    raw_spec: Record = {
        "thinking": {"agentic": 0.0},
        "output_caps": {"default": 64},
        "conventions": ["json"],
        "sampled": {"share": 0.0, "temperature": 0.7, "top_p": 0.9},
    }
    row = train_rows[0] | {"id": "swe-1", "group": "g-swe", "aliases": []}
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:
        final = finalize(row, raw_spec, 8101, tok, 16384, set(), set(), Counter())
    assert final is not None
    assert final["convention"] == "native"
    assert len(sequence(final["tools"])) == 1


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
    assert answer_tokens(
        {"tokens": [4, 5, 99], "stop_type": "eos"}, eog, cap=5, forbidden=frozenset({248045})
    ) == ((4, 5), True)
    assert answer_tokens({"tokens": [4, 5, 6], "stop_type": "limit"}, eog, cap=3) == (
        (4, 5, 6),
        False,
    )
    with pytest.raises(ValueError, match="control token"):
        answer_tokens(
            {"tokens": [4, 248045, 99], "stop_type": "eos"},
            eog,
            cap=5,
            forbidden=frozenset({248045}),
        )
    bad_rows: tuple[Record, ...] = (
        {"tokens": [4, 99, 5], "stop_type": "eos"},
        {"tokens": [4, 5], "stop_type": "limit"},
    )
    for bad in bad_rows:
        with pytest.raises(ValueError):
            answer_tokens(bad, eog, cap=3)
