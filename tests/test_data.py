import gzip
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bitdraft.data.bank import comparison_texts, finalize
from bitdraft.data.conventions import apply
from bitdraft.data.overlap import Index as OverlapIndex
from bitdraft.data.overlap import aliases as overlap_aliases
from bitdraft.data.protection import (
    AGENTIC_REPO_SOURCES,
    ProtectedCode,
    bind_bank_role,
    canonical_identity,
    is_agentic_repo_source,
    sensitive_field,
    sensitive_text,
    tool_families,
)
from bitdraft.data.sources import (
    ADAPTERS,
    COMPANIONS,
    OASST2_AMBIGUOUS_PII,
    TRAINING_FILES,
    oasst1,
    oasst2_flagged,
    oasst2_trees,
    oasst_training,
    reviewed_branches,
    swe_hero_training,
    swe_rebench,
    swe_rebench_training,
    toolace,
    toolace_multiturn,
    tools_from_system,
    validate_source,
)
from bitdraft.data.streams import answer_tokens, publish_shard, shard_binding, verified_shard
from bitdraft.data.tokenizer import Tokenizer
from bitdraft.data.writer import validate_training_row
from bitdraft.io import Record, integer, record, sequence, sha256_file, string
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


def test_swe_hero_training_and_agentic_hooks(
    tmp_path: Path, fake_tokenizer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "swe-hero" in AGENTIC_REPO_SOURCES and is_agentic_repo_source("swe-hero")
    assert is_agentic_repo_source("swe-rebench") and not is_agentic_repo_source("wildchat")

    hero_tools = [
        {
            "type": "function",
            "function": {
                "name": "execute_bash",
                "description": "Run a bash command in the workspace.",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
            },
        }
    ]
    (tmp_path / "tools.json").write_text(json.dumps(hero_tools), encoding="utf-8")
    sys_prompt = "OpenHands agent (contact openhands@all-hands.dev). " + ("x" * 9000)

    def _hist(issue_text: str, *, extra_content: str = "Inspecting files.") -> list[Record]:
        return [
            {"role": "system", "content": sys_prompt, "tool_calls": None, "tool_call_id": None},
            {
                "role": "user",
                "content": f"Wrapper <issue_description>{issue_text}</issue_description> footer",
                "tool_calls": None,
                "tool_call_id": None,
            },
            {
                "role": "assistant",
                "content": extra_content,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "execute_bash", "arguments": '{"command":"ls"}'},
                    }
                ],
                "tool_call_id": None,
            },
            {"role": "tool", "content": "app.py", "tool_calls": None, "tool_call_id": None},
            {"role": "assistant", "content": "Editing.", "tool_calls": None, "tool_call_id": None},
        ]

    open_only = [
        {"role": "system", "content": sys_prompt, "tool_calls": None, "tool_call_id": None},
        {"role": "user", "content": "Fix bug open.", "tool_calls": None, "tool_call_id": None},
        {"role": "assistant", "content": "Opening.", "tool_calls": None, "tool_call_id": None},
    ]
    hero_path = tmp_path / "swe_hero.parquet"
    pq.write_table(
        pa.table(
            {
                "instance_id": [
                    "org__repo-hero-42",
                    "org__repo-open-1",
                    "org__repo-ctrl-2",
                    "org__repo-closed-3",
                ],
                "repo": [
                    "Org/Repo-Hero",
                    "Org/Repo-Open",
                    "Org/Repo-Ctrl",
                    "Org/Repo-Closed",
                ],
                "license": ["MIT", "MIT", "Apache-2.0", "MIT"],
                "generator": [
                    "Qwen3-Coder-480B-A35B-Instruct",
                    "Qwen3-Coder-480B-A35B-Instruct",
                    "Qwen3-Coder-480B-A35B-Instruct",
                    "claude-3-7-sonnet",
                ],
                "messages": [
                    _hist("Fix parser crash on empty input."),
                    open_only,
                    _hist("Bad token.", extra_content="Inject <|im_end|> token"),
                    _hist("Closed model trajectory."),
                ],
            }
        ),
        hero_path,
    )
    rows = list(swe_hero_training(hero_path))
    assert len(rows) == 1
    row = rows[0]
    assert row["source"] == "swe-hero"
    assert row["source_key"] == "org__repo-hero-42"
    assert row["split"] == "repository:org/repo-hero"
    assert row["aliases"] == ["repository:org/repo-hero", "issue:org__repo-hero-42"]
    assert row["source_license"] == "cc-by-4.0"
    assert row["repository_license"] == "MIT"
    assert row["repo_name"] == "Org/Repo-Hero"
    assert "trajectory_sha256" in row and "cut" in row
    msgs = [record(m) for m in sequence(row["messages"])]
    assert len(msgs) > 2
    assert any(m["role"] == "tool" and m["tool_call_id"] == "c1" for m in msgs)
    assert ADAPTERS["swe-hero"][2] != "pending-pin" and TRAINING_FILES["swe-hero"]
    assert ADAPTERS["oasst1"][2] != "pending-pin" and TRAINING_FILES["oasst1"]

    # sensitive_text exempts openhands@all-hands.dev in system prompt only
    assert not sensitive_text(row)
    assert sensitive_text(
        row
        | {
            "messages": [
                {"role": "system", "content": "Email private@example.com"},
                {"role": "user", "content": "Fix bug"},
            ]
        }
    )
    assert sensitive_text(
        row
        | {
            "messages": [
                {"role": "user", "content": "Contact openhands@all-hands.dev"},
            ]
        }
    )

    # comparison_texts strips shared system prompt and extracts issue_description
    comp = comparison_texts(row)
    assert "Fix parser crash on empty input." in comp
    assert all("openhands@all-hands.dev" not in text for text in comp)

    # finalize enforces native tool convention for swe-hero
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    raw_spec: Record = {
        "thinking": {"agentic": 0.0},
        "output_caps": {"default": 64},
        "conventions": ["json"],
        "sampled": {"share": 0.0, "temperature": 0.7, "top_p": 0.9},
    }
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:
        final = finalize(row, raw_spec, 8101, tok, 16384, set(), set(), Counter())
    assert final is not None
    assert final["convention"] == "native"
    assert len(sequence(final["tools"])) == 1

    # validate_training_row enforces repository split + native convention on swe-hero
    repo_name, lic, rev, _ = ADAPTERS["swe-hero"]
    monkeypatch.setitem(TRAINING_FILES["swe-hero"], sha256_file(hero_path), hero_path.name)
    valid_train = final | {
        "role": "train",
        "ancestry": "verified",
        "source_sha256": sha256_file(hero_path),
        "repository": repo_name,
        "license": lic,
        "revision": rev,
    }
    validate_source(valid_train)
    validate_training_row(valid_train)
    for bad in (
        valid_train | {"split": "not-a-repo"},
        valid_train | {"aliases": ["issue:org__repo-hero-42"]},
        valid_train | {"convention": "json"},
    ):
        with pytest.raises(ValueError):
            validate_training_row(bad)

    # bind_bank_role blocks same repo across TRAIN (swe-hero) and DEV (swe-rebench)
    roles: dict[str, str] = {}
    bind_bank_role(valid_train, roles)
    rebench_dev: Record = {
        "id": "swe-rebench-dev-1",
        "group": "swe-rebench:org__repo-hero-99",
        "source": "swe-rebench",
        "source_key": "org__repo-hero-99",
        "role": "dev",
        "split": "repository:org/repo-hero",
        "aliases": ["repository:org/repo-hero", "issue:org__repo-hero-99"],
        "messages": [{"role": "user", "content": "Other issue in same repo."}],
        "tools": hero_tools,
        "token_sha256": canonical_identity({"tokens": [9, 8, 7]}),
    }
    with pytest.raises(ValueError, match="crosses TRAIN and DEV"):
        bind_bank_role(rebench_dev, roles)

    # overlap aliases & index normalize swe-hero prefixes and exempt OpenHands tools
    assert {"org/repo-hero", "org/repo-hero#42"} <= overlap_aliases("swe-hero:org__repo-hero-42")
    idx = OverlapIndex()
    idx.add("train-hero", row)
    other_hero: Record = {
        "id": "swe-hero-other",
        "group": "swe-hero:other__proj-7",
        "source": "swe-hero",
        "source_key": "other__proj-7",
        "split": "repository:other/proj",
        "aliases": ["repository:other/proj", "issue:other__proj-7"],
        "messages": [{"role": "user", "content": "Unrelated task in different repository."}],
        "tools": hero_tools,
    }
    assert not idx.matches(other_hero)
    assert "identity" in idx.matches(rebench_dev)["train-hero"]


def test_oasst1_parquet_and_gzip_hygiene(tmp_path: Path) -> None:
    def _row(
        msg_id: str,
        parent_id: str | None,
        tree_id: str,
        role: str,
        text: str,
        *,
        lang: str = "en",
        rank: float | None = None,
        pii_val: float = 0.0,
        pii_count: int = 3,
        spam_val: float = 0.0,
        fails_task: float = 0.0,
        toxicity: float = 0.05,
        review_result: bool = True,
        deleted: bool = False,
        synthetic: bool = False,
        model_name: str | None = None,
        tree_state: str = "ready_for_export",
    ) -> Record:
        return {
            "message_id": msg_id,
            "parent_id": parent_id,
            "message_tree_id": tree_id,
            "role": role,
            "text": text,
            "lang": lang,
            "rank": rank,
            "review_result": review_result,
            "deleted": deleted,
            "synthetic": synthetic,
            "model_name": model_name,
            "tree_state": tree_state,
            "detoxify": {"toxicity": toxicity},
            "labels": {
                "name": ["pii", "spam", "fails_task"],
                "value": [pii_val, spam_val, fails_task],
                "count": [pii_count, 3, 2],
            },
        }

    records = [
        # Clean English 3-turn tree with noisy siblings
        _row("en-p1", None, "tree-en-mt", "prompter", "Explain binary search briefly."),
        _row(
            "en-a1",
            "en-p1",
            "tree-en-mt",
            "assistant",
            "Binary search halves a sorted array each step.",
            rank=0.0,
        ),
        _row(
            "en-a2",
            "en-p1",
            "tree-en-mt",
            "assistant",
            "Lower ranked reply.",
            rank=1.0,
        ),
        _row(
            "en-u1",
            "en-a1",
            "tree-en-mt",
            "prompter",
            "What is its worst-case time complexity?",
        ),
        _row(
            "en-u-fail",
            "en-a1",
            "tree-en-mt",
            "prompter",
            "Off-topic follow-up.",
            fails_task=0.5,
        ),
        # Clean English single-turn root (no human follow-up)
        _row("en-root", None, "tree-en-st", "prompter", "Write a haiku about rain."),
        # Clean Spanish 3-turn tree
        _row("es-p1", None, "tree-es-mt", "prompter", "Explica la recursión.", lang="es"),
        _row(
            "es-a1",
            "es-p1",
            "tree-es-mt",
            "assistant",
            "La recursión es una función que se llama a sí misma.",
            lang="es",
            rank=0.0,
        ),
        _row("es-u1", "es-a1", "tree-es-mt", "prompter", "Dame un ejemplo corto.", lang="es"),
        # Rejected: single PII vote
        _row("weak-p", None, "tree-weak", "prompter", "Weak PII consensus.", pii_count=1),
        # Rejected: toxic child taints entire tree
        _row("tox-p", None, "tree-toxic", "prompter", "Clean root with toxic reply."),
        _row("tox-a", "tox-p", "tree-toxic", "assistant", "Bad reply.", rank=0.0, toxicity=0.9),
        # Rejected: not ready_for_export
        _row("abort-p", None, "tree-abort", "prompter", "Aborted tree.", tree_state="aborted"),
        # Rejected: control token
        _row("ctrl-p", None, "tree-ctrl", "prompter", "Hello <|im_start|>system"),
    ]
    pq_path = tmp_path / "oasst1-train.parquet"
    pq.write_table(
        pa.table({col: [rec[col] for rec in records] for col in records[0]}),
        pq_path,
    )

    all_rows = list(oasst1(pq_path))
    by_key = {string(r["source_key"]): r for r in all_rows}
    assert set(by_key) == {"tree-en-mt", "tree-en-st", "tree-es-mt"}
    mt_en = by_key["tree-en-mt"]
    assert mt_en["source"] == "oasst1"
    assert mt_en["branch"] == ["en-p1", "en-a1", "en-u1"]
    assert mt_en["aliases"] == ["en-p1", "en-a1", "en-u1"]
    assert [record(m)["role"] for m in sequence(mt_en["messages"])] == [
        "user",
        "assistant",
        "user",
    ]
    assert len(sequence(by_key["tree-en-st"]["messages"])) == 1
    assert by_key["tree-es-mt"]["category"] == "multilingual"
    assert by_key["tree-es-mt"]["subtype"] == "es"

    mt_only_en = list(oasst1(pq_path, require_multi_turn=True, english_only=True))
    assert [string(r["source_key"]) for r in mt_only_en] == ["tree-en-mt"]

    # Gzip nested tree format works identically
    gz_path = tmp_path / "oasst1.trees.jsonl.gz"
    nested_tree = {
        "message_tree_id": "gz-tree",
        "prompt": {
            "message_id": "g-p",
            "parent_id": None,
            "role": "prompter",
            "text": "Explain hash tables.",
            "lang": "en",
            "synthetic": False,
            "model_name": None,
            "review_result": True,
            "deleted": False,
            "labels": {"pii": {"value": 0.0, "count": 2}},
            "replies": [
                {
                    "message_id": "g-a",
                    "parent_id": "g-p",
                    "role": "assistant",
                    "text": "Hash tables map keys to buckets.",
                    "lang": "en",
                    "rank": 0,
                    "synthetic": False,
                    "model_name": None,
                    "review_result": True,
                    "deleted": False,
                    "labels": {"pii": {"value": 0.0, "count": 2}},
                    "replies": [
                        {
                            "message_id": "g-u",
                            "parent_id": "g-a",
                            "role": "prompter",
                            "text": "How are collisions resolved?",
                            "lang": "en",
                            "synthetic": False,
                            "model_name": None,
                            "review_result": True,
                            "deleted": False,
                            "labels": {"pii": {"value": 0.0, "count": 2}},
                            "replies": [],
                        }
                    ],
                }
            ],
        },
    }
    with gzip.open(gz_path, "wt", encoding="utf-8") as sink:
        sink.write(json.dumps(nested_tree) + "\n")
    gz_rows = list(oasst1(gz_path, require_multi_turn=True))
    assert len(gz_rows) == 1 and gz_rows[0]["branch"] == ["g-p", "g-a", "g-u"]


def test_toolace_multiturn_and_single_turn_hash_stability(tmp_path: Path) -> None:
    system_prompt = (
        "Here is a list of functions: "
        '[{"name": "Market Trends API", "description": "Fetch market trends", '
        '"parameters": {"type": "object", "properties": {"from": {"type": "string"}, "limit": {"type": "integer"}}}}, '
        '{"name": "Quote Info", "description": "Get quote details", '
        '"parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}}}]'
    )
    rows_json = [
        {
            "system": system_prompt,
            "conversations": [
                {"from": "user", "value": "Get top 3 US trends."},
                {"from": "assistant", "value": '[Market Trends API(from="2025-01-01", limit=3)]'},
            ],
        },
        {
            "system": system_prompt,
            "conversations": [
                {"from": "user", "value": "Check trends and AAPL quote."},
                {
                    "from": "assistant",
                    "value": '[Market Trends API(from="2025-01-01", limit=2), Quote Info(symbol="AAPL")]',
                },
                {
                    "from": "tool",
                    "value": json.dumps(
                        [
                            {"name": "Market Trends API", "results": ["S&P 500", "NASDAQ"]},
                            {"name": "Quote Info", "results": {"price": 195.2}},
                        ]
                    ),
                },
                {"from": "assistant", "value": "S&P 500 and NASDAQ are leading; AAPL is 195.2."},
                {"from": "user", "value": "Compare AAPL with MSFT too."},
                {"from": "assistant", "value": '[Quote Info(symbol="MSFT")]'},
                {
                    "from": "tool",
                    "value": json.dumps([{"name": "Quote Info", "results": {"price": 410.5}}]),
                },
                {"from": "assistant", "value": "MSFT trades at 410.5."},
            ],
        },
        {
            "system": system_prompt,
            "conversations": [
                {"from": "user", "value": "Malformed multi-turn falls back cleanly."},
                {"from": "assistant", "value": "[Unknown Tool(x=1)]"},
                {"from": "tool", "value": "not-json"},
                {"from": "assistant", "value": "Sorry."},
            ],
        },
    ]
    data_path = tmp_path / "toolace.json"
    data_path.write_text(json.dumps(rows_json), encoding="utf-8")

    st_rows = list(toolace(data_path))
    mt_rows = list(toolace_multiturn(data_path))
    assert len(st_rows) == 3 and len(mt_rows) == 3

    # Default single-turn caller keeps exact hashes & no turn_count field
    assert all("turn_count" not in r and r["subtype"] == "tool_request" for r in st_rows)
    # Single-turn item in multi-turn mode preserves id/source_key/group identically
    assert mt_rows[0]["id"] == st_rows[0]["id"]
    assert mt_rows[0]["source_key"] == st_rows[0]["source_key"]
    assert mt_rows[0]["group"] == st_rows[0]["group"]
    assert mt_rows[0]["turn_count"] == 1

    # Multi-turn item preserves single-turn group & aliases, parses multi-call + reserved kwarg
    mt = mt_rows[1]
    assert mt["group"] == st_rows[1]["group"]
    assert st_rows[1]["id"] in sequence(mt["aliases"])
    assert st_rows[1]["source_key"] in sequence(mt["aliases"])
    assert mt["subtype"] in {"tool_result", "tool_followup"}
    assert integer(mt["turn_count"]) == len(sequence(mt["messages"])) > 1
    msgs = [record(m) for m in sequence(mt["messages"])]
    first_calls = [record(c) for c in sequence(msgs[1]["tool_calls"])]
    assert len(first_calls) == 2
    assert record(first_calls[0]["function"])["name"] == "Market Trends API"
    assert record(record(first_calls[0]["function"])["arguments"]) == {
        "from": "2025-01-01",
        "limit": 2,
    }
    assert msgs[2]["role"] == "tool" and msgs[3]["role"] == "tool"

    # Conventions & bind_bank_role accept multi-turn ToolACE rows cleanly
    rendered_json, remaining = apply("json", msgs, [record(t) for t in sequence(mt["tools"])])
    assert remaining == [] and any("<tool_call>" in string(m["content"]) for m in rendered_json)
    bind_bank_role(
        mt
        | {
            "role": "train",
            "convention": "native",
            "token_sha256": canonical_identity({"tokens": [1, 2, 3]}),
        },
        {},
    )

    # Unparseable multi-turn row gracefully falls back to single-turn request
    assert mt_rows[2]["subtype"] == "tool_request"
    assert mt_rows[2]["turn_count"] == 1
    assert mt_rows[2]["id"] == st_rows[2]["id"]


def test_pg19_and_govreport_clean_boundaries_and_general_prompt(tmp_path: Path) -> None:
    from bitdraft.data.sources import PG19_TASKS, govreport, pg19

    # Fiction-only prompt must be replaced with a general book-excerpt prompt
    assert all("who are the main characters" not in prompt.lower() for _, _, prompt in PG19_TASKS)

    # Construct multi-paragraph book & report texts with distinctive words
    sentences = [
        f"Paragraph {p} sentence {s} discusses historical instrumentation and archival analysis."
        for p in range(200)
        for s in range(3)
    ]
    book_text = "\n\n".join(" ".join(sentences[i : i + 3]) for i in range(0, len(sentences), 3))
    pg_path = tmp_path / "pg19.parquet"
    pq.write_table(
        pa.table({"short_book_title": ["HistoryOfOptics"], "text": [book_text]}), pg_path
    )
    pg_rows = list(pg19(pg_path))
    assert len(pg_rows) == 1
    assert pg_rows[0]["source_license"] == "apache-2.0; public-domain texts"
    pg_content = string(record(sequence(pg_rows[0]["messages"])[0])["content"])
    _, _, pg_excerpt = pg_content.partition("\n\n")
    pos = book_text.find(pg_excerpt)
    assert pos >= 0
    if pos > 0:
        assert book_text[pos - 1].isspace()
    end = pos + len(pg_excerpt)
    if end < len(book_text):
        assert book_text[end].isspace()

    gov_path = tmp_path / "gov.parquet"
    pq.write_table(pa.table({"report": [book_text]}), gov_path)
    gov_rows = list(govreport(gov_path))
    assert len(gov_rows) == 1
    assert gov_rows[0]["source_license"] == "US government works"
    gov_content = string(record(sequence(gov_rows[0]["messages"])[0])["content"])
    _, _, gov_excerpt = gov_content.partition("\n\n")
    assert book_text.startswith(gov_excerpt)
    if len(gov_excerpt) < len(book_text):
        assert book_text[len(gov_excerpt)].isspace()


def test_nemotron_per_row_source_license_and_audit_bank(
    tmp_path: Path, fake_tokenizer: Path
) -> None:
    from bitdraft.data.audit import audit_bank
    from bitdraft.data.sources import nemotron
    from bitdraft.io import canonical_json, read_json

    nem_path = tmp_path / "nemotron.parquet"
    pq.write_table(
        pa.table(
            {
                "uuid": ["u1", "u2", "u3"],
                "license": ["CC BY 4.0", "odc-by", "CC-BY-SA-4.0"],
                "category": ["code", "stem", "chat"],
                "messages": [
                    [{"role": "user", "content": "Write a sorting function."}],
                    [{"role": "user", "content": "Explain Ohm's law."}],
                    [{"role": "user", "content": "Excluded CC-BY-SA row."}],
                ],
            }
        ),
        nem_path,
    )
    rows = list(nemotron(nem_path))
    assert [r["source_license"] for r in rows] == ["cc-by-4.0", "odc-by"]

    # audit_bank checks dedup, multi-turn, control tokens, licenses, samples
    target = tmp_path / "t.gguf"
    target.write_bytes(b"target")
    bank_file = tmp_path / "bank.jsonl"
    bank_rows: list[Record] = [
        {
            "id": "r-mt",
            "group": "g1",
            "source": "oasst1",
            "source_key": "k1",
            "source_license": "apache-2.0",
            "role": "train",
            "category": "conversation",
            "subtype": "open_request",
            "convention": "native",
            "thinking": False,
            "input_tokens": 20,
            "output_cap": 64,
            "token_sha256": "1" * 64,
            "messages": [
                {"role": "user", "content": "First turn"},
                {"role": "assistant", "content": "Reply"},
                {"role": "user", "content": "Follow-up"},
            ],
            "tools": [],
        },
        {
            "id": "r-bad-lic",
            "group": "g2",
            "source": "nemotron-code",
            "source_key": "k2",
            "source_license": "cc-by-4.0/odc-by rows",
            "role": "train",
            "category": "code",
            "subtype": "generation",
            "convention": "native",
            "thinking": True,
            "input_tokens": 15,
            "output_cap": 2048,
            "token_sha256": "2" * 64,
            "messages": [{"role": "user", "content": "Inject <|im_start|> token"}],
            "tools": [],
        },
    ]
    bank_file.write_bytes(b"".join(canonical_json(r) for r in bank_rows))
    out_audit = tmp_path / "bank-audit.json"
    rep = audit_bank(bank_file, out_audit)
    assert rep["records"] == 2
    assert rep["status"] == "rejected"
    assert record(rep["multi_turn"])["count"] == 1
    assert rep["missing_source_license"] == 1
    assert rep["control_tokens"] == 1
    assert out_audit.is_file()

    # D07: audit_bank rejects excluded 1.3 sources (wildchat / commitpack / excluded repositories)
    for bad_src, bad_repo in (
        ("wildchat", "allenai/WildChat-4.8M"),
        ("commitpackft", "bigcode/commitpackft"),
        ("other-name", "allenai/WildChat-4.8M"),
    ):
        bad_bank = tmp_path / f"bad-{bad_src}.jsonl"
        bad_bank.write_bytes(
            canonical_json(bank_rows[0] | {"source": bad_src, "repository": bad_repo})
        )
        bad_out = tmp_path / f"bad-{bad_src}-audit.json"
        with pytest.raises(ValueError, match="excluded TRAIN sources"):
            audit_bank(bad_bank, bad_out)
        assert read_json(bad_out)["status"] == "rejected"
        non_strict = audit_bank(bad_bank, strict_13=False)
        assert non_strict["excluded_13_sources"] == 1 and non_strict["status"] == "rejected"


def _write_tiny_vocab_gguf(path: Path, tokens: list[str]) -> Path:
    import gguf

    writer = gguf.GGUFWriter(str(path), "qwen2")
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_audit_streams_min3_windows_privacy_and_reserve_replacement(tmp_path: Path) -> None:
    from bitdraft.data.audit import audit_streams
    from bitdraft.data.streams import token_stream
    from bitdraft.io import canonical_json, write_json

    vocab = [
        "hello",  # 0
        "Ġworld",  # 1
        "Ġok",  # 2
        "Ġyes",  # 3
        "<think>",  # 4
        "</think>",  # 5
        "Ġbob@corp.com",  # 6
        "<|eos|>",  # 7
    ]
    vocab_gguf = _write_tiny_vocab_gguf(tmp_path / "vocab.gguf", vocab)

    def _rec(rid: str, ans_ids: list[int], *, thinking: bool = False, stop: str = "eos") -> Record:
        prompt = [0, 1]
        all_toks = prompt + ans_ids
        return {
            "id": rid,
            "source": "orca-math",
            "group": f"g-{rid}",
            "topic": "reasoning",
            "aliases": [f"k-{rid}"],
            "role": "train",
            "ancestry": "verified",
            "source_row": {
                "input_tokens": len(prompt),
                "token_sha256": canonical_identity({"tokens": prompt}),
                "thinking": thinking,
            },
            "stream": token_stream(
                rid,
                tuple(all_toks),
                ((len(prompt) - 1, len(all_toks) - 1),),
                len(prompt),
                "a" * 64,
                {"thinking": thinking},
                {
                    "route": "bank-writing-v1",
                    "stop_type": stop,
                    "output_cap": 16,
                    "temperature": 0.0,
                },
            ),
        }

    writer_dir = tmp_path / "writer"
    (writer_dir / "shards").mkdir(parents=True)
    write_json(writer_dir / "specification.json", {"eog_ids": [7]})
    rows = [
        _rec("empty-0", []),  # 0 tokens -> 0 min3 windows -> rejected
        _rec("short-1", [2]),  # 1 token  -> 0 min3 windows -> rejected
        _rec("two-tok-ok", [2, 3]),  # 2 tokens -> 1 valid min3 window -> admitted!
        _rec("pii-ans", [2, 3, 6]),  # email in answer -> rejected
        _rec("think-unbal", [4, 2, 3], thinking=True),  # unbalanced <think> at eos -> tracked
    ]
    shard_path = writer_dir / "shards" / "streams-00000.json"
    write_json(
        shard_path,
        {
            "schema": "token-stream-bank-v1",
            "target_sha256": "a" * 64,
            "protected": ["heldout24"],
            "records": rows,
            "provenance": {
                str(r["id"]): {"category": "reasoning", "subtype": "arithmetic"} for r in rows
            },
            "skipped": [],
        },
    )

    reserve_path = tmp_path / "reserve.jsonl"
    reserve_rows = [
        {
            "id": f"res-{i}",
            "group": f"g-res-{i}",
            "role": "train",
            "source": "orca-math",
            "source_key": f"sk-res-{i}",
            "category": "reasoning",
            "subtype": "arithmetic",
            "thinking": False,
            "token_sha256": canonical_identity({"tokens": [100 + i]}),
        }
        for i in range(4)
    ]
    reserve_path.write_bytes(b"".join(canonical_json(r) for r in reserve_rows))

    repl_out = tmp_path / "replacements.jsonl"
    audit = audit_streams(
        writer_dir,
        vocab_gguf,
        tmp_path / "stream-audit.json",
        reserve_bank=reserve_path,
        replacement_output=repl_out,
    )
    assert audit["status"] == "rejected"
    assert audit["empty_outputs"] == 1 and audit["empty_output_ids"] == ["empty-0"]
    assert set(sequence(audit["zero_window_ids"])) == {"empty-0", "short-1"}
    assert audit["sensitive_answer_ids"] == ["pii-ans"]
    # two-tok-ok (2-token answer) MUST be admitted with 1 valid min3 window!
    assert "two-tok-ok" not in sequence(audit["rejected_ids"])
    assert audit["admitted"] == 2
    assert audit["is_estimate"] is True
    assert audit["estimated_min3_windows"] == audit["total_min3_windows"]
    assert record(audit["think_balance"])["unbalanced_eos"] == 1
    assert len(sequence(audit["replacements"])) == 3
    assert repl_out.is_file()

    # D05-06: Reserve replacement NEVER swaps thinking=True reserve for thinking=False rejection
    think_only_reserve = tmp_path / "think-only-reserve.jsonl"
    think_only_reserve.write_bytes(
        b"".join(canonical_json(r | {"thinking": True}) for r in reserve_rows)
    )
    audit_strict_think = audit_streams(
        writer_dir,
        vocab_gguf,
        reserve_bank=think_only_reserve,
    )
    assert sequence(audit_strict_think["replacements"]) == []
    assert set(sequence(audit_strict_think["unreplaced_ids"])) == {
        "empty-0",
        "short-1",
        "pii-ans",
    }


def test_option_a_exact_dataset_export_jsonl_and_parquet(
    tmp_path: Path,
    fake_tokenizer: Path,
    fake_llama_server: Path,
    fake_capture: Path,
    fake_nvidia_smi: Path,
) -> None:
    from bitdraft.data.audit import export_option_a_dataset
    from bitdraft.data.replay import replay_tokens
    from bitdraft.data.tokenizer import json_rows, parquet_rows
    from bitdraft.data.writer import write_bank
    from bitdraft.io import canonical_json, file_ref, write_json

    vocab = [f"tok{i}" for i in range(60000)]
    vocab_gguf = _write_tiny_vocab_gguf(tmp_path / "vocab.gguf", vocab)

    target = tmp_path / "target.gguf"
    target.write_bytes(b"opt-a-target")
    repo, lic, rev, _ = ADAPTERS["orca-math"]
    approved_sha = next(iter(TRAINING_FILES["orca-math"]))

    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    prot = write_json(
        bank_dir / "protection.json", {"schema": "bank-protection-v1", "identities": ["heldout24"]}
    )
    bank_rows: list[Record] = []
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:
        for i in range(2):
            msgs: list[Record] = [{"role": "user", "content": f"Option A prompt number {i}."}]
            toks = tok.tokenize(tok.render(msgs, [], thinking=False))
            bank_rows.append(
                {
                    "id": f"opta-{i}",
                    "group": f"g-opta-{i}",
                    "source": "orca-math",
                    "source_key": f"sk-opta-{i}",
                    "source_sha256": approved_sha,
                    "source_license": "mit",
                    "source_revision": rev,
                    "repository": repo,
                    "license": lic,
                    "revision": rev,
                    "category": "reasoning",
                    "subtype": "arithmetic",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "split": f"sp-opta-{i}",
                    "aliases": [f"al-opta-{i}"],
                    "messages": msgs,
                    "tools": [],
                    "thinking": False,
                    "output_cap": 20,
                    "input_tokens": len(toks),
                    "token_sha256": canonical_identity({"tokens": list(toks)}),
                    "template_sha256": tok.template_sha256,
                    "protection": file_ref(prot, bank_dir),
                }
            )
    bank_file = bank_dir / "bank.jsonl"
    bank_file.write_bytes(b"".join(canonical_json(r) for r in bank_rows))

    write_spec = write_json(
        tmp_path / "write.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank_file, tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    writer_out = tmp_path / "written"
    write_bank(write_spec, writer_out)

    replay_spec = write_json(
        tmp_path / "replay.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(fake_capture, tmp_path),
            "target": file_ref(target, tmp_path),
            "streams": [file_ref(writer_out / "shards" / "streams-00000.json", tmp_path)],
            "ids": ["opta-0", "opta-1"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    replay_out = tmp_path / "replayed"
    replay_tokens(replay_spec, replay_out)

    jsonl_out = tmp_path / "option-a.jsonl"
    res_jsonl = export_option_a_dataset(bank_file, writer_out, replay_out, vocab_gguf, jsonl_out)
    assert res_jsonl["records"] == 2
    assert record(res_jsonl["licenses"]) == {"mit": 2}
    exported = list(json_rows(jsonl_out))
    assert len(exported) == 2
    assert exported[0]["source_license"] == "mit"
    assert "protection" not in exported[0] and "screen" not in exported[0]
    assert integer(exported[0]["min3_windows"]) >= 1
    assert len(sequence(exported[0]["greedy_ids"])) == len(sequence(exported[0]["logit_positions"]))

    parquet_out = tmp_path / "option-a.parquet"
    res_pq = export_option_a_dataset(bank_file, writer_out, replay_out, vocab_gguf, parquet_out)
    assert res_pq["records"] == 2 and res_pq["format"] == "parquet"
    pq_rows = list(parquet_rows(parquet_out))
    assert len(pq_rows) == 2 and pq_rows[0]["id"] == "opta-0"

    # Rejects calibration row & missing row
    cal_bank = tmp_path / "cal-bank.jsonl"
    cal_bank.write_bytes(canonical_json(bank_rows[0] | {"screen": {"purpose": "calibration"}}))
    with pytest.raises(ValueError, match="calibration"):
        export_option_a_dataset(
            cal_bank, writer_out, replay_out, vocab_gguf, tmp_path / "bad.jsonl"
        )

    short_bank = tmp_path / "short-bank.jsonl"
    short_bank.write_bytes(canonical_json(bank_rows[0]))
    with pytest.raises(ValueError, match="mismatch"):
        export_option_a_dataset(
            short_bank, writer_out, replay_out, vocab_gguf, tmp_path / "bad2.jsonl"
        )

    # D07: export_option_a_dataset rejects excluded 1.3 TRAIN sources (wildchat / commitpackft)
    excl_bank = tmp_path / "excl-bank.jsonl"
    excl_bank.write_bytes(
        b"".join(
            canonical_json(r | {"source": "wildchat", "repository": "allenai/WildChat-4.8M"})
            for r in bank_rows
        )
    )
    with pytest.raises(ValueError, match="excluded 1.3 TRAIN source"):
        export_option_a_dataset(
            excl_bank, writer_out, replay_out, vocab_gguf, tmp_path / "bad-excl.jsonl"
        )


def test_replay_fuse_restart_safety_forecast_chunks_and_teardown(
    tmp_path: Path, fake_tokenizer: Path, fake_llama_server: Path, fake_nvidia_smi: Path
) -> None:
    import os
    import signal
    import subprocess
    import sys

    from bitdraft.data.replay import (
        Stream,
        _forecast_bytes,
        assemble_fused_mixture,
        plan_replay_chunks,
        replay_and_fuse,
    )
    from bitdraft.data.writer import write_bank
    from bitdraft.io import canonical_json, file_ref, fsync_dir, read_json, write_json
    from bitdraft.train.dataset import TrainingCorpus
    from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

    fsync_dir(tmp_path)

    # 1. Verify D19 disk forecast accounts for hidden, 2 * max_raw, fused dtype width, and soft_targets
    fake_stream = Stream(
        row={},
        metadata=tmp_path / "m.json",
        tokens=tuple(range(100)),
        spans=((9, 99),),
        prompt_tokens=10,
        policy="full15",
        source=None,
        target="a" * 64,
    )
    s_map = {"a": fake_stream, "b": fake_stream}
    f_discard = _forecast_bytes(
        s_map,
        ("a", "b"),
        raw_dtype="float16",
        hidden=64,
        soft=16,
        fused_dtype="float32",
        discard_raw=True,
    )
    # 2 * max_raw = 2 * (100 * 64 * 8 * 2) = 204800
    # total_fused = 2 * (100 * 64 * 4) = 51200
    # soft_bytes = 2 * (91 * 16 * 8) = 23296
    assert f_discard == 2 * (100 * 64 * 8 * 2) + 2 * (100 * 64 * 4) + 2 * (91 * 16 * 8)
    f_keep = _forecast_bytes(
        s_map,
        ("a", "b"),
        raw_dtype="float16",
        hidden=64,
        soft=16,
        fused_dtype="float32",
        discard_raw=False,
    )
    # D19: keep_raw counts BOTH retained raw soft.bin and fused cell copy of soft.bin (2 * soft_bytes)
    assert f_keep == 2 * (100 * 64 * 8 * 2) + 2 * (100 * 64 * 4) + 2 * 2 * (91 * 16 * 8)

    # 2. Verify Tokenizer startup failure closes process cleanly (D22)
    bad_tok = tmp_path / "bad-tok"
    bad_tok.write_text("#!/bin/sh\necho '{\"ready\": false}'\nsleep 30\n", encoding="utf-8")
    bad_tok.chmod(0o700)
    with pytest.raises(ValueError, match="authoritative native chat renderer"):
        Tokenizer(bad_tok, tmp_path / "none.gguf", tmp_path / "bad-tok.log")

    # 3. Verify bitdraft.runtime.child parent-death SIGKILL exit (C13)
    marker_pid = tmp_path / "grandchild.pid"
    parent_script = (
        "import os, subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-B', '-m', 'bitdraft.runtime.child', str(os.getpid()), "
        "sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(marker_pid)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(60)\n"
    )
    parent_proc = subprocess.Popen([sys.executable, "-c", parent_script])
    try:
        for _ in range(100):
            if marker_pid.is_file() and marker_pid.read_text().strip():
                break
            subprocess.run([sys.executable, "-c", "import time; time.sleep(0.05)"], check=True)
        child_pid = int(marker_pid.read_text().strip())
        parent_proc.kill()
        parent_proc.wait(timeout=5)
        dead = False
        for _ in range(100):
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                dead = True
                break
            subprocess.run([sys.executable, "-c", "import time; time.sleep(0.05)"], check=True)
        assert dead, f"grandchild {child_pid} survived parent SIGKILL"
    finally:
        if parent_proc.poll() is None:
            parent_proc.send_signal(signal.SIGKILL)
            parent_proc.wait(timeout=5)

    # 4. End-to-end plan_replay_chunks -> replay_and_fuse (fusion-spec guard, scratch cleanup, no-op resume) -> assemble_fused_mixture
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "tiny", geometry=geom, records=1)
    target = tmp_path / "target.gguf"
    target.write_bytes(b"rf-target")

    tiny_cap = tmp_path / "tiny-cap"
    tiny_cap.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import json, struct, sys",
                "from pathlib import Path",
                "TAPS = (2, 6, 10, 14, 18, 22, 26, 30)",
                f"HIDDEN = {geom.hidden}",
                "print(json.dumps({'ready': True}), flush=True)",
                "for raw in sys.stdin:",
                "    if not raw.strip(): continue",
                "    req = json.loads(raw)",
                "    out = Path(req['output'])",
                "    out.mkdir(parents=True, exist_ok=True)",
                "    tokens = [int(t) for t in req['tokens']]",
                "    spans = req['spans']",
                "    positions = [p for a, b in spans for p in range(int(a), int(b) + 1)]",
                "    greedy = [tokens[p + 1] if p + 1 < len(tokens) else 99 for p in positions]",
                "    for idx, tap in enumerate(TAPS):",
                "        vals = [0.125] * (len(tokens) * HIDDEN)",
                "        (out / f'layer-{tap}.f16').write_bytes(struct.pack(f'<{len(vals)}e', *vals))",
                "    meta = {",
                "        'input_tokens': tokens, 'prompt_tokens': int(spans[0][0]) + 1,",
                "        'logit_positions': positions, 'greedy_ids': greedy, 'eog_ids': [99],",
                "        'taps': list(TAPS), 'feature_semantics': 'zero_based_pre_block_input_all_tokens',",
                "        'feature_dtype': 'float16', 'supervised_spans': spans, 'replay': req['replay'],",
                "    }",
                "    (out / 'capture.json').write_text(json.dumps(meta), encoding='utf-8')",
                "    print(json.dumps({'status': 'complete', 'output': str(out)}), flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tiny_cap.chmod(0o700)

    repo, lic, rev, _ = ADAPTERS["orca-math"]
    approved_sha = next(iter(TRAINING_FILES["orca-math"]))
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    prot = write_json(
        bank_dir / "protection.json", {"schema": "bank-protection-v1", "identities": ["heldout24"]}
    )
    rows: list[Record] = []
    with Tokenizer(fake_tokenizer, target, tmp_path / "t.log") as tok:
        for i in range(2):
            msgs: list[Record] = [{"role": "user", "content": f"Chunked replay item {i}."}]
            toks = tok.tokenize(tok.render(msgs, [], thinking=False))
            rows.append(
                {
                    "id": f"cr-{i}",
                    "group": f"g-cr-{i}",
                    "source": "orca-math",
                    "source_key": f"sk-cr-{i}",
                    "source_sha256": approved_sha,
                    "source_license": "mit",
                    "repository": repo,
                    "license": lic,
                    "revision": rev,
                    "category": "reasoning",
                    "subtype": "arithmetic",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "split": f"sp-cr-{i}",
                    "aliases": [f"al-cr-{i}"],
                    "messages": msgs,
                    "tools": [],
                    "thinking": False,
                    "output_cap": 20,
                    "input_tokens": len(toks),
                    "token_sha256": canonical_identity({"tokens": list(toks)}),
                    "template_sha256": tok.template_sha256,
                    "protection": file_ref(prot, bank_dir),
                }
            )
    (bank_dir / "bank.jsonl").write_bytes(b"".join(canonical_json(r) for r in rows))
    wspec = write_json(
        tmp_path / "wspec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank_dir / "bank.jsonl", tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    wout = tmp_path / "wout"
    write_bank(wspec, wout)

    plan_dir = tmp_path / "chunks"
    plan = plan_replay_chunks(
        wout,
        plan_dir,
        binary=tiny_cap,
        target=target,
        chunk_size=1,
        context=1024,
        replay_chunk=32,
        rows=8,
        device="cpu",
        hidden=geom.hidden,
        discard_raw=True,
    )
    assert len(sequence(plan["chunks"])) == 2

    for chunk_entry in sequence(plan["chunks"]):
        rec = record(chunk_entry)
        cspec = plan_dir / string(record(rec["spec"])["path"])
        cout = plan_dir / string(rec["output_dir"])
        res = replay_and_fuse(
            cspec,
            inputs.baseline,
            cout,
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            discard_raw=True,
        )
        assert res["status"] == "complete"
        assert (cout / "fusion-specification.json").is_file()

    # Changed fusion flags must fail on resume (D09)
    c0_rec = record(sequence(plan["chunks"])[0])
    c0_spec = plan_dir / string(record(c0_rec["spec"])["path"])
    c0_out = plan_dir / string(c0_rec["output_dir"])
    with pytest.raises(ValueError, match="changed fusion specification"):
        replay_and_fuse(
            c0_spec,
            inputs.baseline,
            c0_out,
            dtype="f32",
            rows=8,
            device="cpu",
            geometry=geom,
            discard_raw=True,
        )

    # Uncommitted attempt scratch dir for a known spec capture ID is cleaned on discard-raw resume (D15)
    orphan = c0_out / "attempt-0" / "cr-0"
    orphan.mkdir(parents=True, exist_ok=True)
    (orphan / "layer-2.f16").write_bytes(b"stale")
    # Wave 3 #1: Non-plan capture dirs inside authentic attempt-0 and unauthenticated attempt-9 MUST NEVER be deleted
    non_plan_useful = c0_out / "attempt-0" / "useful"
    non_plan_useful.mkdir(parents=True, exist_ok=True)
    (non_plan_useful / "source.json").write_text('{"keep": true}\n', encoding="utf-8")
    fake_attempt = c0_out / "attempt-9"
    (fake_attempt / "useful").mkdir(parents=True, exist_ok=True)
    (fake_attempt / "useful" / "source.json").write_text('{"keep": 9}\n', encoding="utf-8")
    (fake_attempt / "cr-0").mkdir(parents=True, exist_ok=True)
    (fake_attempt / "cr-0" / "layer-2.f16").write_bytes(b"unauth-keep")
    write_json(fake_attempt / "command.json", {"argv": ["unrelated", "tool"], "pending": 1})
    # D15: Unrelated non-numeric attempt dir & unexpected files MUST NEVER be deleted
    archived = c0_out / "attempt-archived" / "useful"
    archived.mkdir(parents=True, exist_ok=True)
    (archived / "layer-2.f16").write_bytes(b"keep-me")
    unexpected = c0_out / "attempt-0" / "user-notes"
    unexpected.mkdir(parents=True, exist_ok=True)
    (unexpected / "notes.txt").write_text("do not delete", encoding="utf-8")
    attempts_before = len(list(c0_out.glob("attempt-*")))
    res_noop = replay_and_fuse(
        c0_spec,
        inputs.baseline,
        c0_out,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
        discard_raw=True,
    )
    assert res_noop["status"] == "complete"
    assert not orphan.exists()
    assert (non_plan_useful / "source.json").is_file()
    assert (fake_attempt / "useful" / "source.json").is_file()
    assert (fake_attempt / "cr-0" / "layer-2.f16").is_file()
    assert (archived / "layer-2.f16").is_file()
    assert (unexpected / "notes.txt").is_file()
    assert len(list(c0_out.glob("attempt-*"))) == attempts_before

    # D15: Symlink inside attempt dir fails closed without deleting target
    sym_target = tmp_path / "external-target"
    sym_target.mkdir()
    (sym_target / "layer-2.f16").write_bytes(b"external")
    sym_link = c0_out / "attempt-0" / "sym-cell"
    sym_link.symlink_to(sym_target)
    with pytest.raises(ValueError, match="symlink"):
        replay_and_fuse(
            c0_spec,
            inputs.baseline,
            c0_out,
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            discard_raw=True,
        )
    assert (sym_target / "layer-2.f16").is_file()
    sym_link.unlink()

    # D09: Cross-route resume rejection (plain replay_tokens refuses fused dir; replay_and_fuse refuses plain dir)
    from bitdraft.data.replay import replay_tokens

    with pytest.raises(ValueError, match="fused replay directory|plain replay_tokens"):
        replay_tokens(c0_spec, c0_out)
    plain_out = tmp_path / "plain-c0"
    replay_tokens(c0_spec, plain_out, hidden=geom.hidden)
    with pytest.raises(ValueError, match="plain replay directory|missing fusion-specification"):
        replay_and_fuse(
            c0_spec,
            inputs.baseline,
            plain_out,
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            discard_raw=True,
        )

    # D09: Resumed fused cell validates complete original provenance (raw_capture, taps, source_metadata)
    c0_prog = read_json(c0_out / "progress.json")
    c0_rec_row = record(sequence(c0_prog["records"])[0])
    c0_meta_path = c0_out / string(record(c0_rec_row["metadata"])["path"])
    orig_meta_bytes = c0_meta_path.read_bytes()
    orig_meta = read_json(c0_meta_path)
    orig_prog_bytes = (c0_out / "progress.json").read_bytes()
    for tampered_meta in (
        {k: v for k, v in orig_meta.items() if k != "raw_capture"},
        orig_meta | {"taps": [2, 6, 10]},
        orig_meta | {"window_policy": "tampered"},
        orig_meta
        | {"token_replay": {"tokens_sha256": record(orig_meta["token_replay"])["tokens_sha256"]}},
    ):
        c0_meta_path.write_bytes(canonical_json(tampered_meta))
        updated_row = dict(c0_rec_row) | {"metadata": file_ref(c0_meta_path, c0_out)}
        (c0_out / "progress.json").write_bytes(canonical_json({"records": [updated_row]}))
        with pytest.raises(ValueError, match="resumed fused replay"):
            replay_and_fuse(
                c0_spec,
                inputs.baseline,
                c0_out,
                dtype="f16",
                rows=8,
                device="cpu",
                geometry=geom,
                discard_raw=True,
            )
    c0_meta_path.write_bytes(orig_meta_bytes)
    (c0_out / "progress.json").write_bytes(orig_prog_bytes)

    # D04: assemble_fused_mixture verifies plan spec pins, chunk count, record IDs & completed output binding
    c1_rec = record(sequence(plan["chunks"])[1])
    c1_out = plan_dir / string(c1_rec["output_dir"])
    # Passing only 1 chunk from a 2-chunk plan MUST fail (both with explicit plan= and auto-discovered plan.json)
    with pytest.raises(ValueError, match="disagree with replay chunk plan"):
        assemble_fused_mixture([c0_out], tmp_path / "partial-mix.json", plan=plan_dir)
    with pytest.raises(ValueError, match="disagree with replay chunk plan"):
        assemble_fused_mixture([c0_out], tmp_path / "partial-mix2.json")
    # Tampering chunk 0's pinned replay-spec.json MUST fail
    orig_c0_spec_bytes = c0_spec.read_bytes()
    c0_spec.write_bytes(orig_c0_spec_bytes + b" ")
    with pytest.raises(ValueError, match="hash mismatch|size mismatch|pin"):
        assemble_fused_mixture(plan_dir, tmp_path / "tampered-spec-mix.json")
    c0_spec.write_bytes(orig_c0_spec_bytes)
    # Partial 1-record corpus against a 2-record plan chunk MUST fail
    orig_plan_bytes = (plan_dir / "plan.json").read_bytes()
    bad_plan = read_json(plan_dir / "plan.json")
    bad_chunks = [record(c) for c in sequence(bad_plan["chunks"])]
    bad_chunks[0] = bad_chunks[0] | {"records": 2}
    write_json(plan_dir / "plan.json", bad_plan | {"records": 3, "chunks": bad_chunks})
    with pytest.raises(ValueError, match="record count mismatch"):
        assemble_fused_mixture(plan_dir, tmp_path / "bad-count-mix.json")
    (plan_dir / "plan.json").write_bytes(orig_plan_bytes)

    # Assemble fused-mixture-v1 (both via plan_dir and explicit [c0_out, c1_out] with plan=)
    mix_path = plan_dir / "mixture.json"
    assembled = assemble_fused_mixture(plan_dir, mix_path)
    assert assembled["components"] == 2 and assembled["records"] == 2
    assert read_json(mix_path)["schema"] == "fused-mixture-v1"
    assembled_explicit = assemble_fused_mixture(
        [c0_out, c1_out], tmp_path / "mix2.json", plan=plan_dir
    )
    assert assembled_explicit["components"] == 2 and assembled_explicit["records"] == 2
    with TrainingCorpus(mix_path, shape=geom, slots=4, min_labels=3, verify=True) as ds:
        assert len(ds.rows) == 2 and ds.fused

    # D19: plan_replay_chunks accepts matching dtype/rows/device/keep_raw/soft_top_k and forecasts 2*soft when keep_raw=True
    keep_plan_dir = tmp_path / "chunks-keep-soft"
    keep_plan = plan_replay_chunks(
        wout,
        keep_plan_dir,
        binary=tiny_cap,
        target=target,
        chunk_size=2,
        context=1024,
        replay_chunk=32,
        hidden=geom.hidden,
        dtype="f16",
        rows=256,
        device="cpu",
        keep_raw=True,
        soft_top_k=8,
    )
    disc_plan_dir = tmp_path / "chunks-disc-soft"
    disc_plan = plan_replay_chunks(
        wout,
        disc_plan_dir,
        binary=tiny_cap,
        target=target,
        chunk_size=2,
        context=1024,
        replay_chunk=32,
        hidden=geom.hidden,
        dtype="f16",
        rows=256,
        device="cpu",
        keep_raw=False,
        soft_top_k=8,
    )
    assert record(keep_plan["fusion_settings"])["keep_raw"] is True
    assert record(keep_plan["fusion_settings"])["soft_top_k"] == 8
    keep_fc = integer(record(sequence(keep_plan["chunks"])[0])["forecast_bytes"])
    disc_fc = integer(record(sequence(disc_plan["chunks"])[0])["forecast_bytes"])
    # keep_raw plan includes extra copy of soft.bin on top of raw+fused
    keep_no_soft = plan_replay_chunks(
        wout,
        tmp_path / "chunks-keep-nosoft",
        binary=tiny_cap,
        target=target,
        chunk_size=2,
        context=1024,
        replay_chunk=32,
        hidden=geom.hidden,
        dtype="f16",
        keep_raw=True,
        soft_top_k=0,
    )
    disc_no_soft = plan_replay_chunks(
        wout,
        tmp_path / "chunks-disc-nosoft",
        binary=tiny_cap,
        target=target,
        chunk_size=2,
        context=1024,
        replay_chunk=32,
        hidden=geom.hidden,
        dtype="f16",
        keep_raw=False,
        soft_top_k=0,
    )
    keep_soft_delta = keep_fc - integer(
        record(sequence(keep_no_soft["chunks"])[0])["forecast_bytes"]
    )
    disc_soft_delta = disc_fc - integer(
        record(sequence(disc_no_soft["chunks"])[0])["forecast_bytes"]
    )
    assert keep_soft_delta == 2 * disc_soft_delta and disc_soft_delta > 0
    with pytest.raises(ValueError, match="disagree"):
        plan_replay_chunks(
            wout,
            tmp_path / "bad-plan-alias",
            binary=tiny_cap,
            target=target,
            keep_raw=True,
            discard_raw=True,
        )

    # D17: replay_tokens and replay_and_fuse refuse rows yielding zero actual min3 windows (fresh & resume)
    disagree_cap = tmp_path / "disagree-cap"
    disagree_cap.write_text(
        tiny_cap.read_text(encoding="utf-8").replace(
            "greedy = [tokens[p + 1] if p + 1 < len(tokens) else 99 for p in positions]",
            "greedy = [99999] * len(positions)",
        ),
        encoding="utf-8",
    )
    disagree_cap.chmod(0o700)
    zero_spec = write_json(
        tmp_path / "zero-win-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(disagree_cap, tmp_path),
            "target": file_ref(target, tmp_path),
            "streams": [file_ref(wout / "shards" / "streams-00000.json", tmp_path)],
            "ids": ["cr-0"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    with pytest.raises(ValueError, match="zero supervision windows"):
        replay_tokens(zero_spec, tmp_path / "zero-plain", hidden=geom.hidden, min_labels=3)
    with pytest.raises(ValueError, match="zero supervision windows"):
        replay_and_fuse(
            zero_spec,
            inputs.baseline,
            tmp_path / "zero-fused",
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            min_labels=3,
        )
    # Also verify resume refuses a previously recorded 0-window row when min_labels=3 is enforced
    # Run without min_labels first so a 0-window cell is saved, then resume with min_labels=3
    zero_resume_dir = tmp_path / "zero-resume"
    replay_tokens(zero_spec, zero_resume_dir, hidden=geom.hidden)
    with pytest.raises(ValueError, match="zero supervision windows"):
        replay_tokens(zero_spec, zero_resume_dir, hidden=geom.hidden, min_labels=3)


def test_writer_forwards_bitdraft_env_and_cancels_on_failure(
    tmp_path: Path,
    fake_tokenizer: Path,
    fake_nvidia_smi: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from bitdraft.data.writer import write_bank
    from bitdraft.io import canonical_json, file_ref, read_json, write_json

    env_dump = tmp_path / "server-env.json"
    calls_log = tmp_path / "server-calls.txt"
    fake_srv = tmp_path / "env-and-fail-server"
    fake_srv.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import http.server, json, os, signal, sys",
                "from pathlib import Path",
                "argv = sys.argv[1:]",
                "port = int(argv[argv.index('--port') + 1])",
                f"Path({str(env_dump)!r}).write_text(json.dumps({{k: v for k, v in os.environ.items() if k.startswith('BITDRAFT_')}}))",
                "fail_mode = os.environ.get('BITDRAFT_TEST_FAIL') == '1'",
                "state = {'calls': 0}",
                "class H(http.server.BaseHTTPRequestHandler):",
                "    def log_message(self, *a): return",
                "    def _send(self, p):",
                "        b = json.dumps(p).encode()",
                "        self.send_response(200)",
                "        self.send_header('Content-Type', 'application/json')",
                "        self.send_header('Content-Length', str(len(b)))",
                "        self.end_headers()",
                "        self.wfile.write(b)",
                "    def do_GET(self):",
                "        if self.path == '/health': self._send({'status': 'ok'})",
                "        else: self.send_error(404)",
                "    def do_POST(self):",
                "        n = int(self.headers.get('Content-Length', '0'))",
                "        body = json.loads(self.rfile.read(n))",
                "        state['calls'] += 1",
                f"        with open({str(calls_log)!r}, 'a') as f: f.write(str(state['calls']) + '\\n')",
                "        if fail_mode and state['calls'] == 1:",
                "            self.send_error(500)",
                "            return",
                "        self._send({",
                "            'tokens': [10, 11, 12, 99], 'content': 'ok', 'stop_type': 'eos',",
                "            'stopping_word': '', 'truncated': False, 'stop': True,",
                "            'tokens_predicted': 4, 'tokens_evaluated': len(body['prompt']),",
                "            'generation_settings': {",
                "                'seed': body['seed'], 'top_k': body['top_k'], 'n_predict': body['n_predict'],",
                "                'temperature': body['temperature'], 'top_p': body['top_p'], 'min_p': body['min_p'],",
                "                'ignore_eos': False, 'grammar': '', 'repeat_penalty': 1.0,",
                "                'frequency_penalty': 0.0, 'presence_penalty': 0.0, 'dynatemp_range': 0.0,",
                "                'speculative.types': 'none',",
                "            },",
                "            'timings': {'draft_n': 0, 'draft_n_accepted': 0, 'prompt_ms': 1.0, 'predicted_ms': 1.0, 'cache_n': 0, 'prompt_n': len(body['prompt']), 'predicted_n': 4},",
                "        })",
                "srv = http.server.ThreadingHTTPServer(('127.0.0.1', port), H)",
                "signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(SystemExit(0)))",
                "try: srv.serve_forever(poll_interval=0.05)",
                "except (KeyboardInterrupt, SystemExit): pass",
                "finally: srv.server_close()",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fake_srv.chmod(0o700)

    target = tmp_path / "target.gguf"
    target.write_bytes(b"env-target")
    repo, lic, rev, _ = ADAPTERS["orca-math"]
    approved_sha = next(iter(TRAINING_FILES["orca-math"]))
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    prot = write_json(
        bank_dir / "protection.json", {"schema": "bank-protection-v1", "identities": ["heldout24"]}
    )
    rows: list[Record] = []
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:
        for i in range(6):
            msgs: list[Record] = [{"role": "user", "content": f"Env forwarding test item {i}."}]
            toks = tok.tokenize(tok.render(msgs, [], thinking=False))
            rows.append(
                {
                    "id": f"ef-{i}",
                    "group": f"g-ef-{i}",
                    "source": "orca-math",
                    "source_key": f"sk-ef-{i}",
                    "source_sha256": approved_sha,
                    "source_license": "mit",
                    "repository": repo,
                    "license": lic,
                    "revision": rev,
                    "category": "reasoning",
                    "subtype": "arithmetic",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "split": f"sp-ef-{i}",
                    "aliases": [f"al-ef-{i}"],
                    "messages": msgs,
                    "tools": [],
                    "thinking": False,
                    "output_cap": 20,
                    "input_tokens": len(toks),
                    "token_sha256": canonical_identity({"tokens": list(toks)}),
                    "template_sha256": tok.template_sha256,
                    "protection": file_ref(prot, bank_dir),
                }
            )
    (bank_dir / "bank.jsonl").write_bytes(b"".join(canonical_json(r) for r in rows))

    # 1. E02: BITDRAFT_* env vars are explicitly forwarded to llama-server
    wspec = write_json(
        tmp_path / "wspec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_srv, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank_dir / "bank.jsonl", tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    monkeypatch.setenv("BITDRAFT_PREFILL", "1")
    monkeypatch.setenv("BITDRAFT_VECTOR", "1")
    res = write_bank(wspec, tmp_path / "env-ok")
    assert res["status"] == "complete"
    forwarded = read_json(env_dump)
    assert forwarded.get("BITDRAFT_PREFILL") == "1"
    assert forwarded.get("BITDRAFT_VECTOR") == "1"

    # 2. D22: Failure on item 0 cancels remaining queued futures instead of running all 6 items
    calls_log.unlink(missing_ok=True)
    monkeypatch.setenv("BITDRAFT_TEST_FAIL", "1")
    fail_spec = write_json(
        tmp_path / "fail-spec.json",
        read_json(wspec) | {"count": 6, "shard_records": 6},
    )
    with pytest.raises((OSError, ValueError)):
        write_bank(fail_spec, tmp_path / "fail-out")
    executed_calls = len(calls_log.read_text(encoding="utf-8").splitlines())
    assert executed_calls < 6


def test_wave3_audit_bank_hides_sensitive_preview_and_stream_quality_strictness(
    tmp_path: Path,
) -> None:
    from bitdraft.cli import main as cli_main
    from bitdraft.data.audit import audit_bank, audit_streams
    from bitdraft.data.streams import token_stream
    from bitdraft.io import canonical_json, read_json, write_json

    # Blocker 5: bank-audit MUST NEVER include sensitive rows in samples previews
    secret_email = "top-secret-leak@private-corp.example"
    secret_key = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEFAKEKEY"
    bank_file = tmp_path / "sensitive-bank.jsonl"
    bank_rows: list[Record] = [
        {
            "id": "aaa-sensitive-only",
            "group": "g-s1",
            "source": "only-sensitive-source",
            "source_key": "sk-s1",
            "source_license": "mit",
            "role": "train",
            "category": "conversation",
            "subtype": "open_request",
            "convention": "native",
            "thinking": False,
            "input_tokens": 12,
            "output_cap": 64,
            "token_sha256": "a" * 64,
            "messages": [{"role": "user", "content": f"Contact {secret_email} urgently."}],
            "tools": [],
        },
        {
            "id": "aaa-sensitive-sibling",
            "group": "g-s2",
            "source": "mixed-source",
            "source_key": "sk-s2",
            "source_license": "mit",
            "role": "train",
            "category": "conversation",
            "subtype": "open_request",
            "convention": "native",
            "thinking": False,
            "input_tokens": 12,
            "output_cap": 64,
            "token_sha256": "b" * 64,
            "messages": [{"role": "user", "content": secret_key}],
            "tools": [],
        },
        {
            "id": "zzz-clean-sibling",
            "group": "g-s3",
            "source": "mixed-source",
            "source_key": "sk-s3",
            "source_license": "mit",
            "role": "train",
            "category": "conversation",
            "subtype": "open_request",
            "convention": "native",
            "thinking": False,
            "input_tokens": 12,
            "output_cap": 64,
            "token_sha256": "c" * 64,
            "messages": [{"role": "user", "content": "Explain binary search cleanly."}],
            "tools": [],
        },
    ]
    bank_file.write_bytes(b"".join(canonical_json(r) for r in bank_rows))
    audit_out = tmp_path / "sensitive-audit.json"
    rep = audit_bank(bank_file, audit_out)
    assert rep["status"] == "rejected"
    assert rep["sensitive_rows"] == 2
    serialized = audit_out.read_text(encoding="utf-8")
    assert secret_email not in serialized
    assert "PRIVATE KEY" not in serialized
    sample_ids = [string(record(s)["id"]) for s in sequence(rep["samples"])]
    assert sample_ids == ["zzz-clean-sibling"]

    # Blocker 6: stream-quality strict Python bools on BOTH rejected row and reserve candidates,
    # plus status="rejected" (CLI exit 2) on skipped or empty shards while preserving report.
    vocab_gguf = _write_tiny_vocab_gguf(
        tmp_path / "vocab.gguf", ["hello", "Ġworld", "Ġok", "Ġyes", "<|eos|>"]
    )

    def _stream_row(rid: str, ans: list[int], thinking: object) -> Record:
        prompt = [0, 1]
        all_toks = prompt + ans
        stream_rec = token_stream(
            rid,
            tuple(all_toks),
            ((len(prompt) - 1, len(all_toks) - 1),),
            len(prompt),
            "a" * 64,
            {"thinking": False},
            {"route": "bank-writing-v1", "stop_type": "eos", "output_cap": 16, "temperature": 0.0},
        ) | {"thinking": thinking}
        return {
            "id": rid,
            "source": "orca-math",
            "group": f"g-{rid}",
            "topic": "reasoning",
            "aliases": [f"k-{rid}"],
            "role": "train",
            "ancestry": "verified",
            "source_row": {
                "input_tokens": len(prompt),
                "token_sha256": canonical_identity({"tokens": prompt}),
                "thinking": thinking,
            },
            "stream": stream_rec,
        }

    # 6a: Reserve candidates with non-bool thinking ("true", None, 0, 1) are NEVER selected
    w_dir = tmp_path / "w-bool"
    (w_dir / "shards").mkdir(parents=True)
    write_json(w_dir / "specification.json", {"eog_ids": [4]})
    rows_bool = [
        _stream_row("rej-false", [], False),
        _stream_row("rej-true", [], True),
        _stream_row("bad-str", [2, 3], "true"),
        _stream_row("bad-none", [2, 3], None),
        _stream_row("bad-zero", [2, 3], 0),
        _stream_row("bad-one", [2, 3], 1),
    ]
    write_json(
        w_dir / "shards" / "streams-00000.json",
        {
            "schema": "token-stream-bank-v1",
            "target_sha256": "a" * 64,
            "protected": ["heldout24"],
            "records": rows_bool,
            "provenance": {
                string(r["id"]): {"category": "reasoning", "subtype": "arithmetic"}
                for r in rows_bool
            },
            "skipped": [],
        },
    )
    malformed_reserve = tmp_path / "malformed-reserve.jsonl"
    malformed_cands: list[Record] = [
        {
            "id": f"bad-cand-{i}",
            "group": f"g-bc-{i}",
            "source": "orca-math",
            "source_key": f"sk-bc-{i}",
            "category": "reasoning",
            "subtype": "arithmetic",
            "thinking": bad_val,
            "token_sha256": canonical_identity({"tokens": [500 + i]}),
        }
        for i, bad_val in enumerate(("true", None, 0, 1))
    ]
    malformed_reserve.write_bytes(b"".join(canonical_json(r) for r in malformed_cands))
    rep_bad_res = audit_streams(w_dir, vocab_gguf, reserve_bank=malformed_reserve)
    assert rep_bad_res["status"] == "rejected"
    assert sequence(rep_bad_res["replacements"]) == []
    assert set(sequence(rep_bad_res["rejected_ids"])) == {
        "rej-false",
        "rej-true",
        "bad-str",
        "bad-none",
        "bad-zero",
        "bad-one",
    }
    assert set(sequence(rep_bad_res["unreplaced_ids"])) == {
        "rej-false",
        "rej-true",
        "bad-str",
        "bad-none",
        "bad-zero",
        "bad-one",
    }

    # Even with valid bool reserve candidates, non-bool rejected rows are NEVER replaced
    valid_reserve = tmp_path / "valid-reserve.jsonl"
    valid_cands: list[Record] = [
        {
            "id": f"good-cand-{i}",
            "group": f"g-gc-{i}",
            "role": "train",
            "source": "orca-math",
            "source_key": f"sk-gc-{i}",
            "category": "reasoning",
            "subtype": "arithmetic",
            "thinking": flag,
            "token_sha256": canonical_identity({"tokens": [600 + i]}),
        }
        for i, flag in enumerate((False, True, False, True))
    ]
    valid_reserve.write_bytes(b"".join(canonical_json(r) for r in valid_cands))
    rep_valid_res = audit_streams(w_dir, vocab_gguf, reserve_bank=valid_reserve)
    replaced_map = {
        string(record(r)["replaced_id"]): string(record(r)["replacement_id"])
        for r in sequence(rep_valid_res["replacements"])
    }
    assert set(replaced_map) == {"rej-false", "rej-true"}
    assert set(sequence(rep_valid_res["unreplaced_ids"])) == {
        "bad-str",
        "bad-none",
        "bad-zero",
        "bad-one",
    }

    # 6b: Shard with skipped records MUST return status="rejected" and CLI exit code 2
    w_skip = tmp_path / "w-skip"
    (w_skip / "shards").mkdir(parents=True)
    write_json(w_skip / "specification.json", {"eog_ids": [4]})
    ok_row = _stream_row("ok-row", [2, 3], False)
    write_json(
        w_skip / "shards" / "streams-00000.json",
        {
            "schema": "token-stream-bank-v1",
            "target_sha256": "a" * 64,
            "protected": ["heldout24"],
            "records": [ok_row],
            "provenance": {"ok-row": {"category": "reasoning", "subtype": "arithmetic"}},
            "skipped": [{"id": "dropped-1", "reason": "server error"}],
        },
    )
    skip_out = tmp_path / "skip-audit.json"
    assert cli_main(["stream-quality", str(w_skip), str(vocab_gguf), str(skip_out)]) == 2
    skip_rep = read_json(skip_out)
    assert skip_rep["status"] == "rejected"
    assert skip_rep["skipped_records"] == 1
    assert skip_rep["admitted"] == 1

    # 6c: Empty shard (zero total / zero admitted records) MUST return status="rejected" and CLI exit code 2
    w_empty = tmp_path / "w-empty"
    (w_empty / "shards").mkdir(parents=True)
    write_json(w_empty / "specification.json", {"eog_ids": [4]})
    write_json(
        w_empty / "shards" / "streams-00000.json",
        {
            "schema": "token-stream-bank-v1",
            "target_sha256": "a" * 64,
            "protected": ["heldout24"],
            "records": [],
            "provenance": {},
            "skipped": [],
        },
    )
    empty_out = tmp_path / "empty-audit.json"
    assert cli_main(["stream-quality", str(w_empty), str(vocab_gguf), str(empty_out)]) == 2
    empty_rep = read_json(empty_out)
    assert empty_rep["status"] == "rejected"
    assert empty_rep["records"] == 0 and empty_rep["admitted"] == 0


def test_wave3_replay_resume_pins_assemble_integrity_and_screened_min3(
    tmp_path: Path,
    fake_tokenizer: Path,
    fake_llama_server: Path,
    fake_nvidia_smi: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    import bitdraft.data.isolation as isolation
    from bitdraft.data.replay import (
        assemble_fused_mixture,
        plan_replay_chunks,
        replay_and_fuse,
        replay_tokens,
    )
    from bitdraft.data.screen import admission
    from bitdraft.data.streams import provenance, publish_shard, shard_binding, token_stream
    from bitdraft.data.writer import write_bank
    from bitdraft.io import canonical_json, file_ref, read_json, write_json
    from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "tiny", geometry=geom, records=1)
    target = tmp_path / "target.gguf"
    target.write_bytes(b"w3-target")
    target_sha = sha256_file(target)

    tiny_cap = tmp_path / "tiny-cap-w3"
    tiny_cap.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import json, struct, sys",
                "from pathlib import Path",
                "TAPS = (2, 6, 10, 14, 18, 22, 26, 30)",
                f"HIDDEN = {geom.hidden}",
                "print(json.dumps({'ready': True}), flush=True)",
                "for raw in sys.stdin:",
                "    if not raw.strip(): continue",
                "    req = json.loads(raw)",
                "    out = Path(req['output'])",
                "    out.mkdir(parents=True, exist_ok=True)",
                "    tokens = [int(t) for t in req['tokens']]",
                "    spans = req['spans']",
                "    positions = [p for a, b in spans for p in range(int(a), int(b) + 1)]",
                "    greedy = [tokens[p + 1] if p + 1 < len(tokens) else 99 for p in positions]",
                "    for tap in TAPS:",
                "        vals = [0.125] * (len(tokens) * HIDDEN)",
                "        (out / f'layer-{tap}.f16').write_bytes(struct.pack(f'<{len(vals)}e', *vals))",
                "    soft = int(req.get('replay', {}).get('soft', 0))",
                "    meta = {",
                "        'input_tokens': tokens, 'prompt_tokens': int(spans[0][0]) + 1,",
                "        'logit_positions': positions, 'greedy_ids': greedy, 'eog_ids': [99],",
                "        'taps': list(TAPS), 'feature_semantics': 'zero_based_pre_block_input_all_tokens',",
                "        'feature_dtype': 'float16', 'supervised_spans': spans, 'replay': req['replay'],",
                "    }",
                "    if soft > 0:",
                "        (out / 'soft.bin').write_bytes(b'\\x00' * (len(positions) * soft * 8))",
                "        meta['soft_targets'] = {'file': 'soft.bin', 'k': soft, 'positions': len(positions)}",
                "    (out / 'capture.json').write_text(json.dumps(meta), encoding='utf-8')",
                "    print(json.dumps({'status': 'complete', 'output': str(out)}), flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tiny_cap.chmod(0o700)

    repo, lic, rev, _ = ADAPTERS["orca-math"]
    approved_sha = next(iter(TRAINING_FILES["orca-math"]))
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    prot = write_json(
        bank_dir / "protection.json", {"schema": "bank-protection-v1", "identities": ["heldout24"]}
    )
    bank_rows: list[Record] = []
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:
        for i in range(2):
            msgs: list[Record] = [{"role": "user", "content": f"Wave 3 item {i}."}]
            toks = tok.tokenize(tok.render(msgs, [], thinking=False))
            bank_rows.append(
                {
                    "id": f"w3-{i}",
                    "group": f"g-w3-{i}",
                    "source": "orca-math",
                    "source_key": f"sk-w3-{i}",
                    "source_sha256": approved_sha,
                    "source_license": "mit",
                    "repository": repo,
                    "license": lic,
                    "revision": rev,
                    "category": "reasoning",
                    "subtype": "arithmetic",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "split": f"sp-w3-{i}",
                    "aliases": [f"al-w3-{i}"],
                    "messages": msgs,
                    "tools": [],
                    "thinking": False,
                    "output_cap": 20,
                    "input_tokens": len(toks),
                    "token_sha256": canonical_identity({"tokens": list(toks)}),
                    "template_sha256": tok.template_sha256,
                    "protection": file_ref(prot, bank_dir),
                }
            )
    (bank_dir / "bank.jsonl").write_bytes(b"".join(canonical_json(r) for r in bank_rows))
    wspec = write_json(
        tmp_path / "wspec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank_dir / "bank.jsonl", tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    wout = tmp_path / "wout"
    write_bank(wspec, wout)

    plan_dir = tmp_path / "plan"
    plan = plan_replay_chunks(
        wout,
        plan_dir,
        binary=tiny_cap,
        target=target,
        chunk_size=1,
        context=1024,
        replay_chunk=32,
        rows=8,
        device="cpu",
        hidden=geom.hidden,
        discard_raw=True,
        soft_top_k=4,
    )
    chunk_outs: list[Path] = []
    chunk_specs: list[Path] = []
    for chunk_entry in sequence(plan["chunks"]):
        rec = record(chunk_entry)
        cspec = plan_dir / string(record(rec["spec"])["path"])
        cout = plan_dir / string(rec["output_dir"])
        chunk_specs.append(cspec)
        chunk_outs.append(cout)
        replay_and_fuse(
            cspec,
            inputs.baseline,
            cout,
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            discard_raw=True,
        )

    c0_spec, c0_out = chunk_specs[0], chunk_outs[0]
    c0_corpus_path = c0_out / "corpus.json"
    c0_result_path = c0_out / "result.json"
    c0_prog_path = c0_out / "progress.json"
    orig_corpus_bytes = c0_corpus_path.read_bytes()
    orig_result_bytes = c0_result_path.read_bytes()
    orig_prog_bytes = c0_prog_path.read_bytes()
    orig_plan_bytes = (plan_dir / "plan.json").read_bytes()

    c0_rec_row = record(sequence(read_json(c0_prog_path)["records"])[0])
    c0_meta_path = c0_out / string(record(c0_rec_row["metadata"])["path"])
    c0_cell_dir = c0_meta_path.parent
    c0_fused_path = c0_cell_dir / "fused.f16"
    c0_soft_path = c0_cell_dir / "soft.bin"
    c0_meas_path = c0_cell_dir / "fusion-measurement.json"
    c0_ts_path = c0_cell_dir / "token-stream.json"
    orig_meta_bytes = c0_meta_path.read_bytes()
    orig_fused_bytes = c0_fused_path.read_bytes()
    orig_soft_bytes = c0_soft_path.read_bytes()
    orig_meas_bytes = c0_meas_path.read_bytes()
    orig_ts_bytes = c0_ts_path.read_bytes()

    # Blocker 2: assemble_fused_mixture rejects unpinned refs, deleted/corrupted payloads, and contradictory fusion_settings
    # 2a. Unpinned result.json["corpus"] (bare string or dict without sha256)
    res_obj = read_json(c0_result_path)
    for bad_corpus_ref in ("corpus.json", {"path": "corpus.json"}):
        write_json(c0_result_path, res_obj | {"corpus": bad_corpus_ref})
        with pytest.raises(ValueError, match="unpinned"):
            assemble_fused_mixture(plan_dir, tmp_path / "bad-res-mix.json")
    c0_result_path.write_bytes(orig_result_bytes)

    # 2b. Deleting or corrupting fused.f16 or soft.bin MUST fail assembly
    c0_fused_path.unlink()
    with pytest.raises(ValueError, match="missing referenced file"):
        assemble_fused_mixture(plan_dir, tmp_path / "del-fused-mix.json")
    c0_fused_path.write_bytes(bytes([b ^ 0xFF for b in orig_fused_bytes]))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        assemble_fused_mixture(plan_dir, tmp_path / "corrupt-fused-mix.json")
    c0_fused_path.write_bytes(orig_fused_bytes)

    c0_soft_path.write_bytes(bytes([b ^ 0xAA for b in orig_soft_bytes]))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        assemble_fused_mixture(plan_dir, tmp_path / "corrupt-soft-mix.json")
    c0_soft_path.write_bytes(orig_soft_bytes)

    # 2c. Unpinned file entry in corpus.json MUST fail assembly
    corp_obj = read_json(c0_corpus_path)
    corp_row0 = dict(record(sequence(corp_obj["records"])[0]))
    unpinned_files = [
        {k: v for k, v in record(f).items() if k != "sha256"} for f in sequence(corp_row0["files"])
    ]
    corp_row0["files"] = unpinned_files
    write_json(c0_corpus_path, corp_obj | {"records": [corp_row0]})
    write_json(c0_result_path, res_obj | {"corpus": file_ref(c0_corpus_path, c0_out)})
    with pytest.raises(ValueError, match="unpinned"):
        assemble_fused_mixture(plan_dir, tmp_path / "unpinned-file-mix.json")
    c0_corpus_path.write_bytes(orig_corpus_bytes)
    c0_result_path.write_bytes(orig_result_bytes)

    # 2d. Contradictory plan fusion_settings MUST fail assembly
    plan_obj = read_json(plan_dir / "plan.json")
    fs = dict(record(plan_obj["fusion_settings"]))
    for bad_fs in (
        fs | {"dtype": "float32"},
        fs | {"rows": 64},
        fs | {"device": "cuda"},
        fs | {"keep_raw": True, "discard_raw": False},
        fs | {"keep_raw": True, "discard_raw": True},
        fs | {"soft_top_k": 0},
    ):
        write_json(plan_dir / "plan.json", plan_obj | {"fusion_settings": bad_fs})
        with pytest.raises(ValueError, match="fusion_settings|fusion-specification"):
            assemble_fused_mixture(plan_dir, tmp_path / "bad-fs-mix.json")
    (plan_dir / "plan.json").write_bytes(orig_plan_bytes)

    # Clean assembly succeeds
    good_mix = assemble_fused_mixture(plan_dir, plan_dir / "mixture.json")
    assert good_mix["records"] == 2

    # Blocker 3: Fused resume requires digest-bearing refs everywhere and validates token-stream.json
    # 3a. Missing sha256 on progress.json metadata or files (fused.f16 / soft.bin / token-stream.json)
    unpinned_meta_row = dict(c0_rec_row) | {
        "metadata": {k: v for k, v in record(c0_rec_row["metadata"]).items() if k != "sha256"}
    }
    write_json(c0_prog_path, {"records": [unpinned_meta_row]})
    with pytest.raises(ValueError, match="unpinned"):
        replay_and_fuse(
            c0_spec, inputs.baseline, c0_out, dtype="f16", rows=8, device="cpu", geometry=geom
        )
    c0_prog_path.write_bytes(orig_prog_bytes)

    for target_file_name in ("fused.f16", "soft.bin", "token-stream.json"):
        stripped_files: list[object] = []
        for f in sequence(c0_rec_row["files"]):
            fr = record(f)
            if Path(string(fr["path"])).name == target_file_name:
                stripped_files.append({k: v for k, v in fr.items() if k != "sha256"})
            else:
                stripped_files.append(fr)
        write_json(c0_prog_path, {"records": [dict(c0_rec_row) | {"files": stripped_files}]})
        with pytest.raises(ValueError, match="unpinned"):
            replay_and_fuse(
                c0_spec, inputs.baseline, c0_out, dtype="f16", rows=8, device="cpu", geometry=geom
            )
    c0_prog_path.write_bytes(orig_prog_bytes)

    # 3b. Missing sha256 on raw_capture, token_replay.source_metadata, fused_source.features
    orig_meta = read_json(c0_meta_path)
    meta_no_raw_sha = orig_meta | {
        "raw_capture": {k: v for k, v in record(orig_meta["raw_capture"]).items() if k != "sha256"}
    }
    tr = dict(record(orig_meta["token_replay"]))
    meta_no_src_sha = orig_meta | {
        "token_replay": tr
        | {
            "source_metadata": {
                k: v for k, v in record(tr["source_metadata"]).items() if k != "sha256"
            }
        }
    }
    fsrc = dict(record(orig_meta["fused_source"]))
    fsrc_feats = [dict(record(f)) for f in sequence(fsrc["features"])]
    fsrc_feats[0].pop("sha256")
    meta_no_feat_sha = orig_meta | {"fused_source": fsrc | {"features": fsrc_feats}}
    for bad_meta in (meta_no_raw_sha, meta_no_src_sha, meta_no_feat_sha):
        c0_meta_path.write_bytes(canonical_json(bad_meta))
        write_json(
            c0_prog_path,
            {"records": [dict(c0_rec_row) | {"metadata": file_ref(c0_meta_path, c0_out)}]},
        )
        with pytest.raises(ValueError, match="unpinned|differs from fusion"):
            replay_and_fuse(
                c0_spec, inputs.baseline, c0_out, dtype="f16", rows=8, device="cpu", geometry=geom
            )
    c0_meta_path.write_bytes(orig_meta_bytes)
    c0_prog_path.write_bytes(orig_prog_bytes)

    # 3c. Tampering fusion-measurement.json fails digest check; re-pinned unpinned converted ref fails unpinned check
    meas_obj = read_json(c0_meas_path)
    write_json(
        c0_meas_path,
        meas_obj
        | {"converted": {k: v for k, v in record(meas_obj["converted"]).items() if k != "sha256"}},
    )
    with pytest.raises(ValueError, match="size mismatch|sha256 mismatch"):
        replay_and_fuse(
            c0_spec, inputs.baseline, c0_out, dtype="f16", rows=8, device="cpu", geometry=geom
        )
    updated_meas_files = [
        file_ref(c0_meas_path, c0_out)
        if Path(string(record(f)["path"])).name == "fusion-measurement.json"
        else f
        for f in sequence(c0_rec_row["files"])
    ]
    write_json(c0_prog_path, {"records": [dict(c0_rec_row) | {"files": updated_meas_files}]})
    with pytest.raises(ValueError, match="unpinned"):
        replay_and_fuse(
            c0_spec, inputs.baseline, c0_out, dtype="f16", rows=8, device="cpu", geometry=geom
        )
    c0_meas_path.write_bytes(orig_meas_bytes)
    c0_prog_path.write_bytes(orig_prog_bytes)

    # 3d. Tampered token-stream.json (tokens / prompt_tokens / tokens_sha256 / unpinned origin.source_metadata)
    orig_ts = read_json(c0_ts_path)
    orig_ts_tokens = [integer(t) for t in sequence(orig_ts["tokens"])]
    altered_tokens = list(orig_ts_tokens)
    altered_tokens[-1] += 1
    ts_origin = dict(record(orig_ts["origin"]))
    for bad_ts in (
        orig_ts
        | {
            "tokens": altered_tokens,
            "tokens_sha256": canonical_identity({"tokens": altered_tokens}),
        },
        orig_ts | {"prompt_tokens": integer(orig_ts["prompt_tokens"]) - 1},
        orig_ts | {"tokens_sha256": "0" * 64},
        orig_ts
        | {
            "origin": ts_origin
            | {
                "source_metadata": {
                    k: v for k, v in record(ts_origin["source_metadata"]).items() if k != "sha256"
                }
            }
        },
    ):
        c0_ts_path.write_bytes(canonical_json(bad_ts))
        updated_files = [
            file_ref(c0_ts_path, c0_out)
            if Path(string(record(f)["path"])).name == "token-stream.json"
            else f
            for f in sequence(c0_rec_row["files"])
        ]
        write_json(c0_prog_path, {"records": [dict(c0_rec_row) | {"files": updated_files}]})
        with pytest.raises(ValueError, match="token-stream|unpinned"):
            replay_and_fuse(
                c0_spec, inputs.baseline, c0_out, dtype="f16", rows=8, device="cpu", geometry=geom
            )
    c0_ts_path.write_bytes(orig_ts_bytes)
    c0_prog_path.write_bytes(orig_prog_bytes)

    # 3e. Plain replay_tokens resume ALSO rejects unpinned raw_capture & tampered token-stream.json
    plain_dir = tmp_path / "plain-w3"
    replay_tokens(c0_spec, plain_dir, hidden=geom.hidden)
    plain_prog_path = plain_dir / "progress.json"
    plain_row0 = record(sequence(read_json(plain_prog_path)["records"])[0])
    plain_meta_path = plain_dir / string(record(plain_row0["metadata"])["path"])
    plain_ts_path = plain_meta_path.parent / "token-stream.json"
    orig_plain_prog = plain_prog_path.read_bytes()
    orig_plain_meta = plain_meta_path.read_bytes()
    orig_plain_ts = plain_ts_path.read_bytes()

    p_meta = read_json(plain_meta_path)
    plain_meta_path.write_bytes(
        canonical_json(
            p_meta
            | {
                "raw_capture": {
                    k: v for k, v in record(p_meta["raw_capture"]).items() if k != "sha256"
                }
            }
        )
    )
    write_json(
        plain_prog_path,
        {"records": [dict(plain_row0) | {"metadata": file_ref(plain_meta_path, plain_dir)}]},
    )
    with pytest.raises(ValueError, match="unpinned"):
        replay_tokens(c0_spec, plain_dir, hidden=geom.hidden)
    plain_meta_path.write_bytes(orig_plain_meta)
    plain_prog_path.write_bytes(orig_plain_prog)

    p_ts = read_json(plain_ts_path)
    plain_ts_path.write_bytes(canonical_json(p_ts | {"tokens_sha256": "f" * 64}))
    p_updated_files = [
        file_ref(plain_ts_path, plain_dir)
        if Path(string(record(f)["path"])).name == "token-stream.json"
        else f
        for f in sequence(plain_row0["files"])
    ]
    write_json(plain_prog_path, {"records": [dict(plain_row0) | {"files": p_updated_files}]})
    with pytest.raises(ValueError, match="token-stream"):
        replay_tokens(c0_spec, plain_dir, hidden=geom.hidden)
    plain_ts_path.write_bytes(orig_plain_ts)
    plain_prog_path.write_bytes(orig_plain_prog)

    # Blocker 4: Screened / 1.3 production replay enforces min_labels >= 3 even when caller passes min_labels=1
    scr_dir = tmp_path / "screened-min3"
    (scr_dir / "shards").mkdir(parents=True)
    scr_spec_obj: Record = {"schema": "bank-writing-v1", "seed": 8101}
    write_json(scr_dir / "specification.json", scr_spec_obj)
    prot_set = {"heldout24"}
    prot_sha = canonical_identity(sorted(prot_set))
    scr_prompt = [10, 11, 12]
    scr_tokens = tuple(
        scr_prompt + [20]
    )  # 1-token answer -> 2 supervised positions -> 0 min3 windows!
    scr_prompt_sha = canonical_identity({"tokens": scr_prompt})
    scr_prov = provenance(bank_rows[0])
    scr_prov_sha = canonical_identity(scr_prov)
    scr_base_row: Record = {
        "id": "scr-0",
        "source": "orca-math",
        "group": "g-scr-0",
        "topic": "reasoning",
        "aliases": ["al-scr-0"],
        "role": "train",
        "ancestry": "verified",
    }
    scr_screen = admission(
        scr_base_row, scr_prompt_sha, target_sha, prot_sha, "fit", "b" * 64, scr_prov_sha
    )
    scr_row: Record = scr_base_row | {
        "screen": scr_screen,
        "source_row": {
            "id": "scr-0",
            "role": "train",
            "group": "g-scr-0",
            "source": "orca-math",
            "input_tokens": len(scr_prompt),
            "token_sha256": scr_prompt_sha,
            "template_sha256": bank_rows[0]["template_sha256"],
            "thinking": False,
            "screen_sha256": canonical_identity(scr_screen),
        },
        "stream": token_stream(
            "scr-0",
            scr_tokens,
            ((len(scr_prompt) - 1, len(scr_tokens) - 1),),
            len(scr_prompt),
            target_sha,
            {"template_sha256": bank_rows[0]["template_sha256"], "thinking": False},
            {"route": "bank-writing-v1", "stop_type": "eos", "output_cap": 16, "temperature": 0.0},
        ),
    }
    scr_shard = scr_dir / "shards" / "streams-00000.json"
    scr_payload = canonical_json(
        {
            "schema": "token-stream-bank-v1",
            "target_sha256": target_sha,
            "protected": sorted(prot_set),
            "records": [scr_row],
            "provenance": {"scr-0": scr_prov},
            "skipped": [],
        }
    )
    publish_shard(scr_shard, scr_payload, shard_binding(scr_spec_obj, ["scr-0"]))
    scr_replay_spec = write_json(
        tmp_path / "scr-replay-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(tiny_cap, tmp_path),
            "target": file_ref(target, tmp_path),
            "streams": [file_ref(scr_shard, tmp_path)],
            "ids": ["scr-0"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    # Explicit min_labels=1 MUST fail on screened replay (both plain & fused)
    with pytest.raises(ValueError, match="min_labels >= 3"):
        replay_tokens(scr_replay_spec, tmp_path / "scr-plain-1", hidden=geom.hidden, min_labels=1)
    with pytest.raises(ValueError, match="min_labels >= 3"):
        replay_and_fuse(
            scr_replay_spec,
            inputs.baseline,
            tmp_path / "scr-fused-1",
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            min_labels=1,
        )
    # Default min_labels=None ALSO enforces min3 and refuses the 0-min3-window screened record
    with pytest.raises(ValueError, match="zero supervision windows"):
        replay_tokens(scr_replay_spec, tmp_path / "scr-plain-none", hidden=geom.hidden)
    with pytest.raises(ValueError, match="zero supervision windows"):
        replay_and_fuse(
            scr_replay_spec,
            inputs.baseline,
            tmp_path / "scr-fused-none",
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
        )
    # And when target_sha == isolation.TARGET, explicit min_labels=1 is refused on unscreened check too
    monkeypatch.setattr(isolation, "TARGET", target_sha)
    with pytest.raises(ValueError, match="min_labels >= 3|screened TRAIN"):
        replay_tokens(c0_spec, tmp_path / "prod-target-1", hidden=geom.hidden, min_labels=1)


def test_wave4_microfixes_provenance_measurement_pin_supervision_audit(
    tmp_path: Path,
    fake_tokenizer: Path,
    fake_llama_server: Path,
    fake_nvidia_smi: Path,
) -> None:
    import sys

    from bitdraft.data.audit import audit_bank, audit_streams
    from bitdraft.data.replay import (
        assemble_fused_mixture,
        plan_replay_chunks,
        replay_and_fuse,
        replay_tokens,
    )
    from bitdraft.data.screen import admission
    from bitdraft.data.streams import provenance, publish_shard, shard_binding, token_stream
    from bitdraft.data.writer import write_bank
    from bitdraft.io import canonical_json, file_ref, read_json, write_json
    from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

    # --- Item 4: Structured message content in sensitive_text + explicit role="heldout" in audit_bank ---
    structured_pii_row: Record = {
        "source": "hermes",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Here is my contact info."},
                    {"type": "text", "text": "contact me@example.com for details"},
                ],
            }
        ],
        "tools": [],
    }
    assert sensitive_text(structured_pii_row)
    assert sensitive_text(
        {
            "source": "hermes",
            "messages": [
                {
                    "role": "assistant",
                    "content": "clean",
                    "reasoning_content": {"notes": ["token sk-1234567890abcdef1234"]},
                }
            ],
            "tools": [],
        }
    )
    # Agentic system prompt structured block still exempts openhands@all-hands.dev only in system role
    assert not sensitive_text(
        {
            "source": "swe-rebench",
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "Contact openhands@all-hands.dev"}],
                }
            ],
            "tools": [],
        }
    )
    assert sensitive_text(
        {
            "source": "swe-rebench",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Contact openhands@all-hands.dev"}],
                }
            ],
            "tools": [],
        }
    )
    # JSON-escaped whitespace before a Python decorator (e.g. \n@server.tool()) is not an email,
    # while real emails after escaped newlines or double backslashes are still caught.
    assert not sensitive_text(
        {
            "source": "toucan",
            "messages": [
                {
                    "role": "system",
                    "content": r"```python\n@server.tool()\ndef my_tool():\r@app.route\t@pytest.mark",
                }
            ],
            "tools": [],
        }
    )
    for must_flag in (
        r"line\nuser@example.com",
        r"line\na@example.com",
        r"path\\n@example.com",
        "n@example.com",
        r"```python\n@server.tool() contact me@example.com",
    ):
        assert sensitive_text(
            {
                "source": "toucan",
                "messages": [{"role": "system", "content": must_flag}],
                "tools": [],
            }
        ), must_flag

    from collections import Counter

    from bitdraft.data.bank import finalize
    from bitdraft.data.protection import canonical_identity

    class _DummyTokenizer:
        template_sha256 = "0" * 64

        def render(self, messages: object, tools: object, *, thinking: bool = False) -> str:
            return str(messages)

        def tokenize(self, text: str) -> list[int]:
            return [1, 2, 3, 4]

    dummy_raw: Record = {
        "thinking": {"tools": 0.0},
        "output_caps": {"default": 64},
        "conventions": ["native"],
        "sampled": {"share": 0.0, "temperature": 0.7, "top_p": 0.9},
    }
    dummy_row: Record = {
        "id": "toucan-identity-key-guard",
        "group": "toucan:guard",
        "source": "toucan",
        "source_key": "guard-key",
        "category": "tools",
        "messages": [
            {"role": "user", "content": "Pick option A"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "choose", "arguments": {"choice": "A"}}}],
            },
        ],
        "tools": [],
    }
    rejected_guard: Counter[str] = Counter()
    seen_guard: set[str] = set()
    sha_a = "559aead08264d5795d3909718cdd05abd49572e84fe55590eef31a88a08fdffd"
    assert (
        finalize(
            dummy_row,
            dummy_raw,
            7,
            _DummyTokenizer(),  # type: ignore[arg-type]
            256,
            {"heldout24"},
            seen_guard,
            rejected_guard,
            protected_keys={sha_a, canonical_identity({"text": "A"})},
        )
        is None
    )
    assert rejected_guard["protected"] == 1
    assert not seen_guard

    bank_audit_file = tmp_path / "w4-bank.jsonl"
    bank_audit_rows: list[Record] = [
        {
            "id": "aaa-explicit-heldout",
            "group": "g-ho",
            "source": "audit-src",
            "source_key": "sk-ho",
            "source_license": "mit",
            "role": "heldout",
            "category": "conversation",
            "subtype": "open_request",
            "convention": "native",
            "thinking": False,
            "input_tokens": 10,
            "output_cap": 32,
            "token_sha256": "1" * 64,
            "messages": [{"role": "user", "content": "SECRET HELDOUT PROMPT CONTENT"}],
            "tools": [],
        },
        {
            "id": "aab-structured-pii",
            "group": "g-spii",
            "source": "audit-src",
            "source_key": "sk-spii",
            "source_license": "mit",
            "role": "train",
            "category": "conversation",
            "subtype": "open_request",
            "convention": "native",
            "thinking": False,
            "input_tokens": 10,
            "output_cap": 32,
            "token_sha256": "2" * 64,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "reach me@example.com"}],
                }
            ],
            "tools": [],
        },
        {
            "id": "zzz-clean-train",
            "group": "g-clean",
            "source": "audit-src",
            "source_key": "sk-clean",
            "source_license": "mit",
            "role": "train",
            "category": "conversation",
            "subtype": "open_request",
            "convention": "native",
            "thinking": False,
            "input_tokens": 10,
            "output_cap": 32,
            "token_sha256": "3" * 64,
            "messages": [{"role": "user", "content": "Explain mergesort."}],
            "tools": [],
        },
    ]
    bank_audit_file.write_bytes(b"".join(canonical_json(r) for r in bank_audit_rows))
    bank_audit_out = tmp_path / "w4-bank-audit.json"
    bank_rep = audit_bank(bank_audit_file, bank_audit_out)
    assert bank_rep["status"] == "rejected"
    assert bank_rep["heldout_rows"] == 1
    assert bank_rep["sensitive_rows"] == 1
    serialized_audit = bank_audit_out.read_text(encoding="utf-8")
    assert "SECRET HELDOUT PROMPT CONTENT" not in serialized_audit
    assert "me@example.com" not in serialized_audit
    assert [string(record(s)["id"]) for s in sequence(bank_rep["samples"])] == ["zzz-clean-train"]

    # --- Item 5: audit_streams reserve selection requires role=="train" and re-checks duplicates in loop ---
    vocab_gguf = _write_tiny_vocab_gguf(
        tmp_path / "w4-vocab.gguf", ["hello", "Ġworld", "Ġok", "Ġyes", "<|eos|>"]
    )

    def _srow(rid: str, prompt: list[int], ans: list[int]) -> Record:
        toks = prompt + ans
        return {
            "id": rid,
            "source": "orca-math",
            "group": f"g-{rid}",
            "topic": "reasoning",
            "aliases": [f"k-{rid}"],
            "role": "train",
            "ancestry": "verified",
            "source_row": {
                "input_tokens": len(prompt),
                "token_sha256": canonical_identity({"tokens": prompt}),
                "thinking": False,
            },
            "stream": token_stream(
                rid,
                tuple(toks),
                ((len(prompt) - 1, len(toks) - 1),),
                len(prompt),
                "a" * 64,
                {"thinking": False},
                {
                    "route": "bank-writing-v1",
                    "stop_type": "eos",
                    "output_cap": 16,
                    "temperature": 0.0,
                },
            ),
        }

    w_res = tmp_path / "w4-res-writer"
    (w_res / "shards").mkdir(parents=True)
    write_json(w_res / "specification.json", {"eog_ids": [4]})
    bad_rows = [
        _srow("rej-0", [0, 1], []),
        _srow("rej-1", [0, 2], []),
        _srow("rej-2", [0, 3], []),
        _srow("rej-3", [1, 2], []),
    ]
    write_json(
        w_res / "shards" / "streams-00000.json",
        {
            "schema": "token-stream-bank-v1",
            "target_sha256": "a" * 64,
            "protected": ["heldout24"],
            "records": bad_rows,
            "provenance": {
                string(r["id"]): {"category": "reasoning", "subtype": "arithmetic"}
                for r in bad_rows
            },
            "skipped": [],
        },
    )
    dup_prompt = canonical_identity({"tokens": [900]})
    res_bank_file = tmp_path / "w4-reserve.jsonl"
    res_bank_rows: list[Record] = [
        # Non-train / missing-role rows MUST be rejected
        {
            "id": "res-heldout",
            "group": "g-res-ho",
            "role": "heldout",
            "source": "orca-math",
            "source_key": "sk-ho",
            "category": "reasoning",
            "subtype": "arithmetic",
            "thinking": False,
            "token_sha256": canonical_identity({"tokens": [801]}),
        },
        {
            "id": "res-dev",
            "group": "g-res-dev",
            "role": "dev",
            "source": "orca-math",
            "source_key": "sk-dev",
            "category": "reasoning",
            "subtype": "arithmetic",
            "thinking": False,
            "token_sha256": canonical_identity({"tokens": [802]}),
        },
        {
            "id": "res-norole",
            "group": "g-res-nr",
            "source": "orca-math",
            "source_key": "sk-nr",
            "category": "reasoning",
            "subtype": "arithmetic",
            "thinking": False,
            "token_sha256": canonical_identity({"tokens": [803]}),
        },
        # Valid train row + duplicates inside reserve_bank itself (dup id, dup group, dup prompt)
        {
            "id": "res-ok-1",
            "group": "g-res-ok-1",
            "role": "train",
            "source": "orca-math",
            "source_key": "sk-ok-1",
            "category": "reasoning",
            "subtype": "arithmetic",
            "thinking": False,
            "token_sha256": dup_prompt,
        },
        {
            "id": "res-ok-1",
            "group": "g-res-dup-id",
            "role": "train",
            "source": "orca-math",
            "source_key": "sk-dup-id",
            "category": "reasoning",
            "subtype": "arithmetic",
            "thinking": False,
            "token_sha256": canonical_identity({"tokens": [901]}),
        },
        {
            "id": "res-dup-group",
            "group": "g-res-ok-1",
            "role": "train",
            "source": "orca-math",
            "source_key": "sk-dup-grp",
            "category": "reasoning",
            "subtype": "arithmetic",
            "thinking": False,
            "token_sha256": canonical_identity({"tokens": [902]}),
        },
        {
            "id": "res-dup-prompt",
            "group": "g-res-dup-prompt",
            "role": "train",
            "source": "orca-math",
            "source_key": "sk-dup-prompt",
            "category": "reasoning",
            "subtype": "arithmetic",
            "thinking": False,
            "token_sha256": dup_prompt,
        },
    ]
    res_bank_file.write_bytes(b"".join(canonical_json(r) for r in res_bank_rows))
    res_rep = audit_streams(w_res, vocab_gguf, reserve_bank=res_bank_file)
    picked_ids = [string(record(r)["replacement_id"]) for r in sequence(res_rep["replacements"])]
    assert picked_ids == ["res-ok-1"]
    assert len(sequence(res_rep["unreplaced_ids"])) == 3

    # --- Items 1, 2, 3: Replay provenance, target_sha256, pinned fusion-measurement.json, up-to-15 min_labels=15 ---
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "w4-tiny", geometry=geom, records=1)
    target = tmp_path / "w4-target.gguf"
    target.write_bytes(b"w4-target")
    target_sha = sha256_file(target)

    tiny_cap = tmp_path / "w4-tiny-cap"
    tiny_cap.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import json, struct, sys",
                "from pathlib import Path",
                "TAPS = (2, 6, 10, 14, 18, 22, 26, 30)",
                f"HIDDEN = {geom.hidden}",
                "print(json.dumps({'ready': True}), flush=True)",
                "for raw in sys.stdin:",
                "    if not raw.strip(): continue",
                "    req = json.loads(raw)",
                "    out = Path(req['output'])",
                "    out.mkdir(parents=True, exist_ok=True)",
                "    tokens = [int(t) for t in req['tokens']]",
                "    spans = req['spans']",
                "    positions = [p for a, b in spans for p in range(int(a), int(b) + 1)]",
                "    greedy = [tokens[p + 1] if p + 1 < len(tokens) else 99 for p in positions]",
                "    for tap in TAPS:",
                "        vals = [0.25] * (len(tokens) * HIDDEN)",
                "        (out / f'layer-{tap}.f16').write_bytes(struct.pack(f'<{len(vals)}e', *vals))",
                "    meta = {",
                "        'input_tokens': tokens, 'prompt_tokens': int(spans[0][0]) + 1,",
                "        'logit_positions': positions, 'greedy_ids': greedy, 'eog_ids': [99],",
                "        'taps': list(TAPS), 'feature_semantics': 'zero_based_pre_block_input_all_tokens',",
                "        'feature_dtype': 'float16', 'supervised_spans': spans, 'replay': req['replay'],",
                "    }",
                "    (out / 'capture.json').write_text(json.dumps(meta), encoding='utf-8')",
                "    print(json.dumps({'status': 'complete', 'output': str(out)}), flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tiny_cap.chmod(0o700)

    repo, lic, rev, _ = ADAPTERS["orca-math"]
    approved_sha = next(iter(TRAINING_FILES["orca-math"]))
    bank_dir = tmp_path / "w4-bank-dir"
    bank_dir.mkdir()
    prot = write_json(
        bank_dir / "protection.json", {"schema": "bank-protection-v1", "identities": ["heldout24"]}
    )
    with Tokenizer(fake_tokenizer, target, tmp_path / "w4-tok.log") as tok:
        msgs: list[Record] = [{"role": "user", "content": "Wave 4 replay test."}]
        toks = tok.tokenize(tok.render(msgs, [], thinking=False))
        template_sha = tok.template_sha256
        bank_row: Record = {
            "id": "w4-0",
            "group": "g-w4-0",
            "source": "orca-math",
            "source_key": "sk-w4-0",
            "source_sha256": approved_sha,
            "source_license": "mit",
            "repository": repo,
            "license": lic,
            "revision": rev,
            "category": "reasoning",
            "subtype": "arithmetic",
            "convention": "native",
            "role": "train",
            "ancestry": "verified",
            "split": "sp-w4-0",
            "aliases": ["al-w4-0"],
            "messages": msgs,
            "tools": [],
            "thinking": False,
            "output_cap": 20,
            "input_tokens": len(toks),
            "token_sha256": canonical_identity({"tokens": list(toks)}),
            "template_sha256": template_sha,
            "protection": file_ref(prot, bank_dir),
        }
    (bank_dir / "bank.jsonl").write_bytes(canonical_json(bank_row))
    wspec = write_json(
        tmp_path / "w4-wspec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank_dir / "bank.jsonl", tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 1,
            "seed": 8201,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 1,
            "context_checkpoints": False,
        },
    )
    wout = tmp_path / "w4-wout"
    write_bank(wspec, wout)

    plan_dir = tmp_path / "w4-plan"
    plan = plan_replay_chunks(
        wout,
        plan_dir,
        binary=tiny_cap,
        target=target,
        chunk_size=1,
        context=1024,
        replay_chunk=32,
        rows=8,
        device="cpu",
        hidden=geom.hidden,
        discard_raw=True,
    )
    chunk0 = record(sequence(plan["chunks"])[0])
    c0_spec = plan_dir / string(record(chunk0["spec"])["path"])
    c0_out = plan_dir / string(chunk0["output_dir"])
    replay_and_fuse(
        c0_spec,
        inputs.baseline,
        c0_out,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
        discard_raw=True,
    )

    c0_corpus_path = c0_out / "corpus.json"
    c0_result_path = c0_out / "result.json"
    c0_prog_path = c0_out / "progress.json"
    orig_corpus = c0_corpus_path.read_bytes()
    orig_result = c0_result_path.read_bytes()
    orig_prog = c0_prog_path.read_bytes()

    row0 = record(sequence(read_json(c0_corpus_path)["records"])[0])
    c0_meta_path = c0_out / string(record(row0["metadata"])["path"])
    c0_meas_path = c0_meta_path.parent / "fusion-measurement.json"
    orig_meta = c0_meta_path.read_bytes()
    orig_meas = c0_meas_path.read_bytes()

    # Item 2: fusion-measurement.json MUST be pinned in files and tampering relative_l2 MUST fail resume & assembly
    file_names = {Path(string(record(f)["path"])).name for f in sequence(row0["files"])}
    assert "fusion-measurement.json" in file_names

    tampered_meas = read_json(c0_meas_path) | {"relative_l2": 123.0}
    c0_meas_path.write_bytes(canonical_json(tampered_meas))
    with pytest.raises(ValueError, match="size mismatch|sha256 mismatch"):
        replay_and_fuse(
            c0_spec, inputs.baseline, c0_out, dtype="f16", rows=8, device="cpu", geometry=geom
        )
    with pytest.raises(ValueError, match="size mismatch|sha256 mismatch"):
        assemble_fused_mixture(plan_dir, tmp_path / "tampered-meas-mix.json")
    c0_meas_path.write_bytes(orig_meas)

    # Removing fusion-measurement.json from pinned files MUST fail resume & assembly
    files_no_meas = [
        f
        for f in sequence(row0["files"])
        if Path(string(record(f)["path"])).name != "fusion-measurement.json"
    ]
    write_json(c0_prog_path, {"records": [dict(row0) | {"files": files_no_meas}]})
    with pytest.raises(ValueError, match="fusion-measurement.json"):
        replay_and_fuse(
            c0_spec, inputs.baseline, c0_out, dtype="f16", rows=8, device="cpu", geometry=geom
        )
    c0_prog_path.write_bytes(orig_prog)

    corp_obj = read_json(c0_corpus_path)
    res_obj = read_json(c0_result_path)
    write_json(c0_corpus_path, corp_obj | {"records": [dict(row0) | {"files": files_no_meas}]})
    write_json(c0_result_path, res_obj | {"corpus": file_ref(c0_corpus_path, c0_out)})
    with pytest.raises(ValueError, match="fusion-measurement.json"):
        assemble_fused_mixture(plan_dir, tmp_path / "missing-meas-pin-mix.json")
    c0_corpus_path.write_bytes(orig_corpus)
    c0_result_path.write_bytes(orig_result)

    # Item 1: assemble_fused_mixture requires raw_capture, token_replay.source_metadata, and matching target_sha256
    meta_obj = read_json(c0_meta_path)
    no_raw_capture = {k: v for k, v in meta_obj.items() if k != "raw_capture"}
    no_token_replay = {k: v for k, v in meta_obj.items() if k != "token_replay"}
    tr_no_src = {
        k: v for k, v in record(meta_obj["token_replay"]).items() if k != "source_metadata"
    }
    no_src_meta = meta_obj | {"token_replay": tr_no_src}
    wrong_target_meta = meta_obj | {"target_sha256": "f" * 64}
    for bad_meta, expected_msg in (
        (no_raw_capture, "raw_capture"),
        (no_token_replay, "token_replay"),
        (no_src_meta, "source_metadata"),
        (wrong_target_meta, "target_sha256"),
    ):
        c0_meta_path.write_bytes(canonical_json(bad_meta))
        re_pinned_row = dict(row0) | {"metadata": file_ref(c0_meta_path, c0_out)}
        write_json(c0_corpus_path, corp_obj | {"records": [re_pinned_row]})
        write_json(c0_result_path, res_obj | {"corpus": file_ref(c0_corpus_path, c0_out)})
        with pytest.raises(ValueError, match=expected_msg):
            assemble_fused_mixture(plan_dir, tmp_path / f"bad-{expected_msg}-mix.json")
    c0_meta_path.write_bytes(orig_meta)
    c0_corpus_path.write_bytes(orig_corpus)
    c0_result_path.write_bytes(orig_result)

    # Clean assembly still passes
    ok_mix = assemble_fused_mixture(plan_dir, plan_dir / "mixture.json")
    assert ok_mix["records"] == 1

    # Item 3: up-to-15 screened record with 0 min3 windows MUST fail with min_labels=15 on fresh & resumed plain/fused replay
    up15_meta = _meta([10, 11, 12, 20], 3, [2, 3], [20, 99], spans=[[2, 3]]) | {
        "window_policy": "up-to-15",
        "replay": {"chunk": 32},
    }
    # Legacy default still falls back to 1-label tails when min_labels=15
    assert len(capture_supervision("u15", up15_meta, min_labels=15, allow_tails=False)) == 2
    # Non-fallback mode returns zero windows
    assert (
        capture_supervision(
            "u15", up15_meta, min_labels=15, allow_tails=False, allow_legacy_fallback=False
        )
        == []
    )

    u15_dir = tmp_path / "w4-up15-screened"
    (u15_dir / "shards").mkdir(parents=True)
    u15_spec_obj: Record = {"schema": "bank-writing-v1", "seed": 8201}
    write_json(u15_dir / "specification.json", u15_spec_obj)
    prot_set = {"heldout24"}
    prot_sha = canonical_identity(sorted(prot_set))
    u15_prompt = [10, 11, 12]
    u15_tokens = tuple(u15_prompt + [20])  # 0 min3 windows!
    u15_prompt_sha = canonical_identity({"tokens": u15_prompt})
    u15_prov = provenance(bank_row)
    u15_prov_sha = canonical_identity(u15_prov)
    u15_base: Record = {
        "id": "u15-0",
        "source": "orca-math",
        "group": "g-u15-0",
        "topic": "reasoning",
        "aliases": ["al-u15-0"],
        "role": "train",
        "ancestry": "verified",
    }
    u15_screen = admission(
        u15_base, u15_prompt_sha, target_sha, prot_sha, "fit", "b" * 64, u15_prov_sha
    )
    u15_row: Record = u15_base | {
        "window_policy": "up-to-15",
        "screen": u15_screen,
        "source_row": {
            "id": "u15-0",
            "role": "train",
            "group": "g-u15-0",
            "source": "orca-math",
            "input_tokens": len(u15_prompt),
            "token_sha256": u15_prompt_sha,
            "template_sha256": template_sha,
            "thinking": False,
            "screen_sha256": canonical_identity(u15_screen),
        },
        "stream": token_stream(
            "u15-0",
            u15_tokens,
            ((len(u15_prompt) - 1, len(u15_tokens) - 1),),
            len(u15_prompt),
            target_sha,
            {"template_sha256": template_sha, "thinking": False},
            {"route": "bank-writing-v1", "stop_type": "eos", "output_cap": 16, "temperature": 0.0},
        ),
    }
    u15_shard = u15_dir / "shards" / "streams-00000.json"
    publish_shard(
        u15_shard,
        canonical_json(
            {
                "schema": "token-stream-bank-v1",
                "target_sha256": target_sha,
                "protected": sorted(prot_set),
                "records": [u15_row],
                "provenance": {"u15-0": u15_prov},
                "skipped": [],
            }
        ),
        shard_binding(u15_spec_obj, ["u15-0"]),
    )
    u15_replay_spec = write_json(
        tmp_path / "u15-replay-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(tiny_cap, tmp_path),
            "target": file_ref(target, tmp_path),
            "streams": [file_ref(u15_shard, tmp_path)],
            "ids": ["u15-0"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    # Fresh plain & fused replay with min_labels=15 MUST reject the 0-min3 up-to-15 screened record
    with pytest.raises(ValueError, match="zero supervision windows"):
        replay_tokens(u15_replay_spec, tmp_path / "u15-plain-15", hidden=geom.hidden, min_labels=15)
    with pytest.raises(ValueError, match="zero supervision windows"):
        replay_and_fuse(
            u15_replay_spec,
            inputs.baseline,
            tmp_path / "u15-fused-15",
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            min_labels=15,
        )

    # Resumed plain & fused replay with min_labels=15 MUST ALSO reject a pre-existing 0-min3 up-to-15 cell
    unscr_row = {k: v for k, v in u15_row.items() if k != "screen"}
    unscr_row["source_row"] = {
        k: v for k, v in record(u15_row["source_row"]).items() if k != "screen_sha256"
    }
    unscr_shard = write_json(
        tmp_path / "u15-unscr-shard.json",
        {
            "schema": "token-stream-bank-v1",
            "target_sha256": target_sha,
            "protected": sorted(prot_set),
            "records": [unscr_row],
            "provenance": {"u15-0": u15_prov},
            "skipped": [],
        },
    )
    unscr_replay_spec = write_json(
        tmp_path / "u15-unscr-replay-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(tiny_cap, tmp_path),
            "target": file_ref(target, tmp_path),
            "streams": [file_ref(unscr_shard, tmp_path)],
            "ids": ["u15-0"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    plain_resume_dir = tmp_path / "u15-plain-resume"
    replay_tokens(unscr_replay_spec, plain_resume_dir, hidden=geom.hidden)
    with pytest.raises(ValueError, match="zero supervision windows"):
        replay_tokens(unscr_replay_spec, plain_resume_dir, hidden=geom.hidden, min_labels=15)

    fused_resume_dir = tmp_path / "u15-fused-resume"
    replay_and_fuse(
        unscr_replay_spec,
        inputs.baseline,
        fused_resume_dir,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
    )
    with pytest.raises(ValueError, match="zero supervision windows"):
        replay_and_fuse(
            unscr_replay_spec,
            inputs.baseline,
            fused_resume_dir,
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            min_labels=15,
        )


def test_wave5_assemble_provenance_and_explicit_dir_binding(
    tmp_path: Path,
    fake_tokenizer: Path,
    fake_llama_server: Path,
    fake_nvidia_smi: Path,
) -> None:
    import sys

    from bitdraft.data.replay import (
        assemble_fused_mixture,
        plan_replay_chunks,
        replay_and_fuse,
    )
    from bitdraft.data.writer import write_bank
    from bitdraft.io import canonical_json, file_ref, read_json, write_json
    from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "w5-tiny", geometry=geom, records=1)
    target = tmp_path / "w5-target.gguf"
    target.write_bytes(b"w5-target")

    tiny_cap = tmp_path / "w5-tiny-cap"
    tiny_cap.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import json, struct, sys",
                "from pathlib import Path",
                "TAPS = (2, 6, 10, 14, 18, 22, 26, 30)",
                f"HIDDEN = {geom.hidden}",
                "print(json.dumps({'ready': True}), flush=True)",
                "for raw in sys.stdin:",
                "    if not raw.strip(): continue",
                "    req = json.loads(raw)",
                "    out = Path(req['output'])",
                "    out.mkdir(parents=True, exist_ok=True)",
                "    tokens = [int(t) for t in req['tokens']]",
                "    spans = req['spans']",
                "    positions = [p for a, b in spans for p in range(int(a), int(b) + 1)]",
                "    greedy = [tokens[p + 1] if p + 1 < len(tokens) else 99 for p in positions]",
                "    for tap in TAPS:",
                "        vals = [0.25] * (len(tokens) * HIDDEN)",
                "        (out / f'layer-{tap}.f16').write_bytes(struct.pack(f'<{len(vals)}e', *vals))",
                "    meta = {",
                "        'input_tokens': tokens, 'prompt_tokens': int(spans[0][0]) + 1,",
                "        'logit_positions': positions, 'greedy_ids': greedy, 'eog_ids': [99],",
                "        'taps': list(TAPS), 'feature_semantics': 'zero_based_pre_block_input_all_tokens',",
                "        'feature_dtype': 'float16', 'supervised_spans': spans, 'replay': req['replay'],",
                "    }",
                "    (out / 'capture.json').write_text(json.dumps(meta), encoding='utf-8')",
                "    print(json.dumps({'status': 'complete', 'output': str(out)}), flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tiny_cap.chmod(0o700)

    repo, lic, rev, _ = ADAPTERS["orca-math"]
    approved_sha = next(iter(TRAINING_FILES["orca-math"]))
    bank_dir = tmp_path / "w5-bank"
    bank_dir.mkdir()
    prot = write_json(
        bank_dir / "protection.json", {"schema": "bank-protection-v1", "identities": ["heldout24"]}
    )
    bank_rows: list[Record] = []
    with Tokenizer(fake_tokenizer, target, tmp_path / "w5-tok.log") as tok:
        for i in range(2):
            msgs: list[Record] = [{"role": "user", "content": f"Wave 5 replay record {i}."}]
            toks = tok.tokenize(tok.render(msgs, [], thinking=False))
            bank_rows.append(
                {
                    "id": f"w5-{i}",
                    "group": f"g-w5-{i}",
                    "source": "orca-math",
                    "source_key": f"sk-w5-{i}",
                    "source_sha256": approved_sha,
                    "source_license": "mit",
                    "repository": repo,
                    "license": lic,
                    "revision": rev,
                    "category": "reasoning",
                    "subtype": "arithmetic",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "split": f"sp-w5-{i}",
                    "aliases": [f"al-w5-{i}"],
                    "messages": msgs,
                    "tools": [],
                    "thinking": False,
                    "output_cap": 20,
                    "input_tokens": len(toks),
                    "token_sha256": canonical_identity({"tokens": list(toks)}),
                    "template_sha256": tok.template_sha256,
                    "protection": file_ref(prot, bank_dir),
                }
            )
    (bank_dir / "bank.jsonl").write_bytes(b"".join(canonical_json(r) for r in bank_rows))
    wspec = write_json(
        tmp_path / "w5-wspec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank_dir / "bank.jsonl", tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8301,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    wout = tmp_path / "w5-wout"
    write_bank(wspec, wout)

    # --- Part A (Blocker 2): Plan-bound assembly validates token-stream.json, raw_capture, and source_metadata ---
    plan_dir = tmp_path / "w5-plan"
    plan = plan_replay_chunks(
        wout,
        plan_dir,
        binary=tiny_cap,
        target=target,
        chunk_size=1,
        context=1024,
        replay_chunk=32,
        rows=8,
        device="cpu",
        hidden=geom.hidden,
        discard_raw=True,
    )
    c_specs: list[Path] = []
    c_outs: list[Path] = []
    for entry in sequence(plan["chunks"]):
        rec = record(entry)
        cspec = plan_dir / string(record(rec["spec"])["path"])
        cout = plan_dir / string(rec["output_dir"])
        c_specs.append(cspec)
        c_outs.append(cout)
        replay_and_fuse(
            cspec,
            inputs.baseline,
            cout,
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            discard_raw=True,
        )

    c0_out, c1_out = c_outs[0], c_outs[1]
    c0_corpus_path = c0_out / "corpus.json"
    c0_result_path = c0_out / "result.json"
    orig_c0_corpus = c0_corpus_path.read_bytes()
    orig_c0_result = c0_result_path.read_bytes()
    c0_corp = read_json(c0_corpus_path)
    c0_res = read_json(c0_result_path)
    c0_row = record(sequence(c0_corp["records"])[0])
    c0_meta_path = c0_out / string(record(c0_row["metadata"])["path"])
    c0_cell = c0_meta_path.parent
    c0_ts_path = c0_cell / "token-stream.json"
    c0_cap_path = c0_cell / "capture.json"
    orig_c0_meta = c0_meta_path.read_bytes()
    orig_c0_ts = c0_ts_path.read_bytes()
    orig_c0_cap = c0_cap_path.read_bytes()

    c1_row = record(sequence(read_json(c1_out / "corpus.json")["records"])[0])
    c1_cell = (c1_out / string(record(c1_row["metadata"])["path"])).parent
    c1_cap_path = c1_cell / "capture.json"

    def _repin_c0(
        *,
        new_meta: Record | None = None,
        new_files: list[object] | None = None,
    ) -> None:
        if new_meta is not None:
            c0_meta_path.write_bytes(canonical_json(new_meta))
        updated_row = dict(c0_row) | {
            "metadata": file_ref(c0_meta_path, c0_out),
            "files": new_files
            if new_files is not None
            else [
                file_ref(c0_out / string(record(f)["path"]), c0_out)
                for f in sequence(c0_row["files"])
            ],
        }
        write_json(c0_corpus_path, c0_corp | {"records": [updated_row]})
        write_json(c0_result_path, c0_res | {"corpus": file_ref(c0_corpus_path, c0_out)})

    def _restore_c0() -> None:
        c0_meta_path.write_bytes(orig_c0_meta)
        c0_ts_path.write_bytes(orig_c0_ts)
        c0_cap_path.write_bytes(orig_c0_cap)
        c0_corpus_path.write_bytes(orig_c0_corpus)
        c0_result_path.write_bytes(orig_c0_result)

    # 2a. Missing pinned token-stream.json in files MUST fail assembly
    files_no_ts: list[object] = [
        f
        for f in sequence(c0_row["files"])
        if Path(string(record(f)["path"])).name != "token-stream.json"
    ]
    _repin_c0(new_files=files_no_ts)
    with pytest.raises(ValueError, match="token-stream"):
        assemble_fused_mixture(plan_dir, tmp_path / "w5-missing-ts.json")
    _restore_c0()

    # 2b. Contradictory token-stream.json (tokens, prompt_tokens, tokens_sha256, target_sha256, origin.source_metadata)
    orig_ts_obj = read_json(c0_ts_path)
    orig_tokens = [integer(t) for t in sequence(orig_ts_obj["tokens"])]
    alt_tokens = list(orig_tokens)
    alt_tokens[-1] += 1
    dummy_other_file = write_json(tmp_path / "w5-other-src.json", {"unrelated": True})
    for bad_ts in (
        orig_ts_obj
        | {"tokens": alt_tokens, "tokens_sha256": canonical_identity({"tokens": alt_tokens})},
        orig_ts_obj | {"prompt_tokens": integer(orig_ts_obj["prompt_tokens"]) - 1},
        orig_ts_obj | {"tokens_sha256": "0" * 64},
        orig_ts_obj | {"target_sha256": "f" * 64},
        orig_ts_obj
        | {
            "origin": dict(record(orig_ts_obj["origin"]))
            | {"source_metadata": file_ref(dummy_other_file, c0_cell)}
        },
    ):
        c0_ts_path.write_bytes(canonical_json(bad_ts))
        _repin_c0()
        with pytest.raises(ValueError, match="token-stream"):
            assemble_fused_mixture(plan_dir, tmp_path / "w5-bad-ts.json")
    _restore_c0()

    # 2c. Pinned raw_capture pointing to unrelated capture or disagreeing on fields/id/target_sha256
    orig_meta_obj = read_json(c0_meta_path)
    orig_cap_obj = read_json(c0_cap_path)
    # Unrelated record's capture.json pinned as raw_capture
    _repin_c0(new_meta=orig_meta_obj | {"raw_capture": file_ref(c1_cap_path, c0_cell)})
    with pytest.raises(ValueError, match="raw_capture"):
        assemble_fused_mixture(plan_dir, tmp_path / "w5-unrelated-cap.json")
    _restore_c0()

    alt_greedy = list(sequence(orig_cap_obj["greedy_ids"]))
    alt_greedy[0] = integer(alt_greedy[0]) + 7
    for bad_cap in (
        orig_cap_obj | {"prompt_tokens": integer(orig_cap_obj["prompt_tokens"]) - 1},
        orig_cap_obj | {"input_tokens": alt_tokens},
        orig_cap_obj | {"logit_positions": [0]},
        orig_cap_obj | {"greedy_ids": alt_greedy},
        orig_cap_obj | {"target_sha256": "e" * 64},
        orig_cap_obj | {"id": "w5-wrong-id"},
    ):
        c0_cap_path.write_bytes(canonical_json(bad_cap))
        _repin_c0(new_meta=orig_meta_obj | {"raw_capture": file_ref(c0_cap_path, c0_cell)})
        with pytest.raises(ValueError, match="raw_capture"):
            assemble_fused_mixture(plan_dir, tmp_path / "w5-bad-cap.json")
    _restore_c0()

    # 2d. Pinned token_replay.source_metadata pointing to an unrelated shard (missing id or wrong role/group/source/tokens_sha256)
    orig_shard_path = wout / "shards" / "streams-00000.json"
    orig_shard = read_json(orig_shard_path)
    shard_recs = [record(r) for r in sequence(orig_shard["records"])]
    rec0_shard = shard_recs[0]
    rec1_shard = shard_recs[1]
    bad_shards: list[tuple[str, Record]] = [
        ("missing_id", orig_shard | {"records": [rec1_shard]}),
        ("wrong_group", orig_shard | {"records": [rec0_shard | {"group": "g-other"}]}),
        ("wrong_source", orig_shard | {"records": [rec0_shard | {"source": "other-src"}]}),
        ("wrong_role", orig_shard | {"records": [rec0_shard | {"role": "dev"}]}),
        (
            "wrong_tokens",
            orig_shard
            | {
                "records": [
                    rec0_shard
                    | {
                        "stream": record(rec0_shard["stream"])
                        | {
                            "tokens": alt_tokens,
                            "tokens_sha256": canonical_identity({"tokens": alt_tokens}),
                        }
                    }
                ]
            },
        ),
        ("not_a_shard", {"unrelated": "json"}),
    ]
    for label, shard_body in bad_shards:
        bad_shard_path = write_json(tmp_path / f"w5-bad-shard-{label}.json", shard_body)
        bad_tr = dict(record(orig_meta_obj["token_replay"])) | {
            "source_metadata": file_ref(bad_shard_path, c0_cell)
        }
        c0_ts_path.write_bytes(
            canonical_json(
                orig_ts_obj
                | {
                    "origin": dict(record(orig_ts_obj["origin"]))
                    | {"source_metadata": file_ref(bad_shard_path, c0_cell)}
                }
            )
        )
        _repin_c0(new_meta=orig_meta_obj | {"token_replay": bad_tr})
        with pytest.raises(ValueError, match="source_metadata"):
            assemble_fused_mixture(plan_dir, tmp_path / f"w5-bad-src-{label}.json")
    _restore_c0()

    # Clean plan-bound assembly succeeds
    assert assemble_fused_mixture(plan_dir, plan_dir / "mixture.json")["records"] == 2

    # --- Part B (Blocker 3): Explicit-directory assembly (no plan.json) requires both spec files & binds stream target ---
    standalone_spec = write_json(
        tmp_path / "w5-standalone-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(tiny_cap, tmp_path),
            "target": file_ref(target, tmp_path),
            "streams": [file_ref(orig_shard_path, tmp_path)],
            "ids": ["w5-0", "w5-1"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
            "strict_greedy": True,
        },
    )
    standalone_dir = tmp_path / "w5-standalone-fused"
    replay_and_fuse(
        standalone_spec,
        inputs.baseline,
        standalone_dir,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
        discard_raw=True,
    )
    # Clean explicit-dir assembly (with NO plan.json anywhere in ancestors) succeeds
    ok_explicit = assemble_fused_mixture([standalone_dir], tmp_path / "w5-explicit-ok.json")
    assert ok_explicit["components"] == 1 and ok_explicit["records"] == 2

    sd_spec = standalone_dir / "specification.json"
    sd_fspec = standalone_dir / "fusion-specification.json"
    sd_res = standalone_dir / "result.json"
    sd_corp = standalone_dir / "corpus.json"
    orig_sd_spec = sd_spec.read_bytes()
    orig_sd_fspec = sd_fspec.read_bytes()
    orig_sd_res = sd_res.read_bytes()
    orig_sd_corp = sd_corp.read_bytes()

    # Deleting specification.json, fusion-specification.json, BOTH, or ALL THREE MUST fail!
    for to_delete in (
        (sd_spec,),
        (sd_fspec,),
        (sd_spec, sd_fspec),
        (sd_spec, sd_fspec, sd_res),
    ):
        for p in to_delete:
            p.unlink()
        with pytest.raises(ValueError, match="incomplete fused chunk output binding"):
            assemble_fused_mixture([standalone_dir], tmp_path / "w5-explicit-missing.json")
        sd_spec.write_bytes(orig_sd_spec)
        sd_fspec.write_bytes(orig_sd_fspec)
        sd_res.write_bytes(orig_sd_res)

    # Inconsistent fusion-specification.json vs result.json MUST fail
    write_json(sd_fspec, read_json(sd_fspec) | {"rows": 16})
    with pytest.raises(ValueError, match="result.json disagrees"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w5-explicit-fspec-mismatch.json")
    sd_fspec.write_bytes(orig_sd_fspec)

    # Substituted target in specification.json + corpus.json + metadata (with real stream/shard target) MUST fail!
    fake_target = "d" * 64
    sd_corp_obj = read_json(sd_corp)
    sd_rows = [record(r) for r in sequence(sd_corp_obj["records"])]
    sd_meta_backups: list[tuple[Path, bytes]] = []
    updated_sd_rows: list[Record] = []
    for r in sd_rows:
        mp = standalone_dir / string(record(r["metadata"])["path"])
        sd_meta_backups.append((mp, mp.read_bytes()))
        mp.write_bytes(canonical_json(read_json(mp) | {"target_sha256": fake_target}))
        updated_sd_rows.append(dict(r) | {"metadata": file_ref(mp, standalone_dir)})
    sd_spec_obj = read_json(sd_spec)
    sd_spec.write_bytes(
        canonical_json(
            sd_spec_obj | {"target": dict(record(sd_spec_obj["target"])) | {"sha256": fake_target}}
        )
    )
    write_json(sd_corp, sd_corp_obj | {"target_sha256": fake_target, "records": updated_sd_rows})
    write_json(sd_res, read_json(sd_res) | {"corpus": file_ref(sd_corp, standalone_dir)})
    with pytest.raises(ValueError, match="target_sha256|token-stream"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w5-explicit-sub-target.json")
    for mp, raw_bytes in sd_meta_backups:
        mp.write_bytes(raw_bytes)
    sd_spec.write_bytes(orig_sd_spec)
    sd_corp.write_bytes(orig_sd_corp)
    sd_res.write_bytes(orig_sd_res)

    # Tampered token-stream.json target_sha256 (even re-pinned in corpus.json) MUST fail explicit-dir assembly!
    sd_row0 = sd_rows[0]
    sd_ts0 = (standalone_dir / string(record(sd_row0["metadata"])["path"])).parent / (
        "token-stream.json"
    )
    orig_sd_ts0 = sd_ts0.read_bytes()
    sd_ts0.write_bytes(canonical_json(read_json(sd_ts0) | {"target_sha256": fake_target}))
    repinned_files0 = [
        file_ref(standalone_dir / string(record(f)["path"]), standalone_dir)
        for f in sequence(sd_row0["files"])
    ]
    write_json(
        sd_corp,
        sd_corp_obj | {"records": [dict(sd_row0) | {"files": repinned_files0}, sd_rows[1]]},
    )
    write_json(sd_res, read_json(sd_res) | {"corpus": file_ref(sd_corp, standalone_dir)})
    with pytest.raises(ValueError, match="token-stream"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w5-explicit-bad-ts-target.json")
    sd_ts0.write_bytes(orig_sd_ts0)
    sd_corp.write_bytes(orig_sd_corp)
    sd_res.write_bytes(orig_sd_res)

    # Clean explicit-dir assembly still passes after restore
    assert (
        assemble_fused_mixture([standalone_dir], tmp_path / "w5-explicit-ok2.json")["records"] == 2
    )

    # Also verify record-level source_metadata shard validation (id/role/group/source/tokens_sha256)
    # directly when the bad shard IS listed as the sole pinned stream in specification.json["streams"]
    sd_meta0_path = standalone_dir / string(record(sd_row0["metadata"])["path"])
    sd_cell0 = sd_meta0_path.parent
    orig_sd_meta0 = sd_meta0_path.read_bytes()
    sd_meta0_obj = read_json(sd_meta0_path)
    sd_ts0_obj = read_json(sd_ts0)
    sd_spec_base = read_json(sd_spec)
    sd_fspec_base = read_json(sd_fspec)
    orig_shard_tmp = orig_shard | {"protection": file_ref(prot, tmp_path)}
    explicit_bad_shards: list[tuple[str, Record, str]] = [
        (
            "missing_id",
            orig_shard_tmp | {"records": [rec1_shard]},
            "missing from the authenticated",
        ),
        (
            "wrong_group",
            orig_shard_tmp | {"records": [rec0_shard | {"group": "g-other"}, rec1_shard]},
            "identity",
        ),
        (
            "wrong_source",
            orig_shard_tmp | {"records": [rec0_shard | {"source": "other-src"}, rec1_shard]},
            "identity",
        ),
        (
            "wrong_role",
            orig_shard_tmp | {"records": [rec0_shard | {"role": "dev"}, rec1_shard]},
            "unprotected verified TRAIN",
        ),
        (
            "wrong_tokens",
            orig_shard_tmp
            | {
                "records": [
                    rec0_shard
                    | {
                        "stream": record(rec0_shard["stream"])
                        | {
                            "tokens": alt_tokens,
                            "tokens_sha256": canonical_identity({"tokens": alt_tokens}),
                        }
                    },
                    rec1_shard,
                ]
            },
            "replayed tokens, positions or storage differ",
        ),
        ("not_a_shard", {"unrelated": "json"}, "unsupported replay input schema"),
    ]
    for label, shard_body, expected_err in explicit_bad_shards:
        bad_shard_p = write_json(tmp_path / f"w5-explicit-shard-{label}.json", shard_body)
        new_sd_spec = sd_spec_base | {"streams": [file_ref(bad_shard_p, standalone_dir)]}
        sd_spec.write_bytes(canonical_json(new_sd_spec))
        new_sd_fspec = sd_fspec_base | {"replay_spec_sha256": canonical_identity(new_sd_spec)}
        sd_fspec.write_bytes(canonical_json(new_sd_fspec))
        sd_meta0_path.write_bytes(
            canonical_json(
                sd_meta0_obj
                | {
                    "token_replay": dict(record(sd_meta0_obj["token_replay"]))
                    | {"source_metadata": file_ref(bad_shard_p, sd_cell0)}
                }
            )
        )
        sd_ts0.write_bytes(
            canonical_json(
                sd_ts0_obj
                | {
                    "origin": dict(record(sd_ts0_obj["origin"]))
                    | {"source_metadata": file_ref(bad_shard_p, sd_cell0)}
                }
            )
        )
        repinned_row0 = dict(sd_row0) | {
            "metadata": file_ref(sd_meta0_path, standalone_dir),
            "files": [
                file_ref(standalone_dir / string(record(f)["path"]), standalone_dir)
                for f in sequence(sd_row0["files"])
            ],
        }
        write_json(sd_corp, sd_corp_obj | {"records": [repinned_row0, sd_rows[1]]})
        write_json(
            sd_res,
            read_json(sd_res)
            | {
                "corpus": file_ref(sd_corp, standalone_dir),
                "fusion_spec_sha256": canonical_identity(new_sd_fspec),
            },
        )
        with pytest.raises(ValueError, match=expected_err):
            assemble_fused_mixture([standalone_dir], tmp_path / f"w5-exp-src-{label}.json")
    sd_meta0_path.write_bytes(orig_sd_meta0)
    sd_ts0.write_bytes(orig_sd_ts0)
    sd_spec.write_bytes(orig_sd_spec)
    sd_fspec.write_bytes(orig_sd_fspec)
    sd_corp.write_bytes(orig_sd_corp)
    sd_res.write_bytes(orig_sd_res)
    assert (
        assemble_fused_mixture([standalone_dir], tmp_path / "w5-explicit-ok3.json")["records"] == 2
    )


def test_wave6_assemble_stream_admission_pinning_spec_and_result(
    tmp_path: Path,
    fake_tokenizer: Path,
    fake_llama_server: Path,
    fake_nvidia_smi: Path,
) -> None:
    import sys

    from bitdraft.data.replay import (
        assemble_fused_mixture,
        plan_replay_chunks,
        replay_and_fuse,
    )
    from bitdraft.data.writer import write_bank
    from bitdraft.io import canonical_json, file_ref, read_json, write_json
    from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "w6-tiny", geometry=geom, records=1)
    target = tmp_path / "w6-target.gguf"
    target.write_bytes(b"w6-target")

    tiny_cap = tmp_path / "w6-tiny-cap"
    tiny_cap.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import json, struct, sys",
                "from pathlib import Path",
                "TAPS = (2, 6, 10, 14, 18, 22, 26, 30)",
                f"HIDDEN = {geom.hidden}",
                "print(json.dumps({'ready': True}), flush=True)",
                "for raw in sys.stdin:",
                "    if not raw.strip(): continue",
                "    req = json.loads(raw)",
                "    out = Path(req['output'])",
                "    out.mkdir(parents=True, exist_ok=True)",
                "    tokens = [int(t) for t in req['tokens']]",
                "    spans = req['spans']",
                "    positions = [p for a, b in spans for p in range(int(a), int(b) + 1)]",
                "    greedy = [tokens[p + 1] if p + 1 < len(tokens) else 99 for p in positions]",
                "    for tap in TAPS:",
                "        vals = [0.25] * (len(tokens) * HIDDEN)",
                "        (out / f'layer-{tap}.f16').write_bytes(struct.pack(f'<{len(vals)}e', *vals))",
                "    meta = {",
                "        'input_tokens': tokens, 'prompt_tokens': int(spans[0][0]) + 1,",
                "        'logit_positions': positions, 'greedy_ids': greedy, 'eog_ids': [99],",
                "        'taps': list(TAPS), 'feature_semantics': 'zero_based_pre_block_input_all_tokens',",
                "        'feature_dtype': 'float16', 'supervised_spans': spans, 'replay': req['replay'],",
                "    }",
                "    (out / 'capture.json').write_text(json.dumps(meta), encoding='utf-8')",
                "    print(json.dumps({'status': 'complete', 'output': str(out)}), flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tiny_cap.chmod(0o700)

    repo, lic, rev, _ = ADAPTERS["orca-math"]
    approved_sha = next(iter(TRAINING_FILES["orca-math"]))
    bank_dir = tmp_path / "w6-bank"
    bank_dir.mkdir()
    prot = write_json(
        bank_dir / "protection.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24", "dev-secret-w6"]},
    )
    bank_rows: list[Record] = []
    with Tokenizer(fake_tokenizer, target, tmp_path / "w6-tok.log") as tok:
        for i in range(2):
            msgs: list[Record] = [{"role": "user", "content": f"Wave 6 replay record {i}."}]
            toks = tok.tokenize(tok.render(msgs, [], thinking=False))
            bank_rows.append(
                {
                    "id": f"w6-{i}",
                    "group": f"g-w6-{i}",
                    "source": "orca-math",
                    "source_key": f"sk-w6-{i}",
                    "source_sha256": approved_sha,
                    "source_license": "mit",
                    "repository": repo,
                    "license": lic,
                    "revision": rev,
                    "category": "reasoning",
                    "subtype": "arithmetic",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "split": f"sp-w6-{i}",
                    "aliases": [f"al-w6-{i}"],
                    "messages": msgs,
                    "tools": [],
                    "thinking": False,
                    "output_cap": 20,
                    "input_tokens": len(toks),
                    "token_sha256": canonical_identity({"tokens": list(toks)}),
                    "template_sha256": tok.template_sha256,
                    "protection": file_ref(prot, bank_dir),
                }
            )
    (bank_dir / "bank.jsonl").write_bytes(b"".join(canonical_json(r) for r in bank_rows))
    wspec = write_json(
        tmp_path / "w6-wspec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank_dir / "bank.jsonl", tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8601,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    wout = tmp_path / "w6-wout"
    write_bank(wspec, wout)
    orig_shard_path = wout / "shards" / "streams-00000.json"
    orig_shard = read_json(orig_shard_path)
    shard_recs = [record(r) for r in sequence(orig_shard["records"])]

    # Build BOTH a plan-bound chunk directory AND a standalone explicit-directory fused chunk
    plan_dir = tmp_path / "w6-plan"
    plan = plan_replay_chunks(
        wout,
        plan_dir,
        binary=tiny_cap,
        target=target,
        chunk_size=1,
        context=1024,
        replay_chunk=32,
        rows=8,
        device="cpu",
        hidden=geom.hidden,
        discard_raw=True,
    )
    for entry in sequence(plan["chunks"]):
        rec = record(entry)
        replay_and_fuse(
            plan_dir / string(record(rec["spec"])["path"]),
            inputs.baseline,
            plan_dir / string(rec["output_dir"]),
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            discard_raw=True,
        )
    c0_rec = record(sequence(plan["chunks"])[0])
    c0_plan_spec = plan_dir / string(record(c0_rec["spec"])["path"])
    c0_out = plan_dir / string(c0_rec["output_dir"])

    standalone_spec = write_json(
        tmp_path / "w6-standalone-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(tiny_cap, tmp_path),
            "target": file_ref(target, tmp_path),
            "streams": [file_ref(orig_shard_path, tmp_path)],
            "ids": ["w6-0", "w6-1"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
            "strict_greedy": True,
        },
    )
    standalone_dir = tmp_path / "w6-standalone-fused"
    replay_and_fuse(
        standalone_spec,
        inputs.baseline,
        standalone_dir,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
        discard_raw=True,
    )

    # Clean baselines pass
    assert assemble_fused_mixture(plan_dir, tmp_path / "w6-plan-ok.json")["records"] == 2
    assert assemble_fused_mixture([standalone_dir], tmp_path / "w6-exp-ok.json")["records"] == 2

    sd_spec = standalone_dir / "specification.json"
    sd_fspec = standalone_dir / "fusion-specification.json"
    sd_corp = standalone_dir / "corpus.json"
    sd_res = standalone_dir / "result.json"
    orig_sd_spec = sd_spec.read_bytes()
    orig_sd_fspec = sd_fspec.read_bytes()
    orig_sd_corp = sd_corp.read_bytes()
    orig_sd_res = sd_res.read_bytes()

    sd_corp_obj = read_json(sd_corp)
    sd_rows = [record(r) for r in sequence(sd_corp_obj["records"])]
    sd_meta0 = standalone_dir / string(record(sd_rows[0]["metadata"])["path"])
    sd_cell0 = sd_meta0.parent
    sd_ts0 = sd_cell0 / "token-stream.json"
    orig_sd_meta0 = sd_meta0.read_bytes()
    orig_sd_ts0 = sd_ts0.read_bytes()

    def _restore_standalone() -> None:
        sd_meta0.write_bytes(orig_sd_meta0)
        sd_ts0.write_bytes(orig_sd_ts0)
        sd_spec.write_bytes(orig_sd_spec)
        sd_fspec.write_bytes(orig_sd_fspec)
        sd_corp.write_bytes(orig_sd_corp)
        sd_res.write_bytes(orig_sd_res)

    def _repin_standalone(
        *,
        new_spec: Record | None = None,
        new_fspec: Record | None = None,
        new_corp: Record | None = None,
        new_res_extra: Record | None = None,
    ) -> None:
        cur_spec = read_json(sd_spec) if new_spec is None else new_spec
        if new_spec is not None:
            sd_spec.write_bytes(canonical_json(cur_spec))
        cur_fspec = (
            (read_json(sd_fspec) | {"replay_spec_sha256": canonical_identity(cur_spec)})
            if new_fspec is None
            else new_fspec
        )
        sd_fspec.write_bytes(canonical_json(cur_fspec))
        cur_corp = read_json(sd_corp) if new_corp is None else new_corp
        if new_corp is not None:
            write_json(sd_corp, cur_corp)
        cur_res = read_json(sd_res) | {
            "corpus": file_ref(sd_corp, standalone_dir),
            "fusion_spec_sha256": canonical_identity(cur_fspec),
        }
        if new_res_extra is not None:
            cur_res = cur_res | new_res_extra
        write_json(sd_res, cur_res)

    # --- Blocker 1a: Record explicitly protected by its pinned shard (via shard protected list OR protection.json) ---
    orig_shard_tmp = orig_shard | {"protection": file_ref(prot, tmp_path)}
    prot_shard_path = write_json(
        tmp_path / "w6-protected-shard.json",
        orig_shard_tmp | {"protected": ["heldout24", "dev-secret-w6", "w6-0"]},
    )
    _repin_standalone(
        new_spec=read_json(sd_spec) | {"streams": [file_ref(prot_shard_path, standalone_dir)]},
        new_corp=read_json(sd_corp) | {"protected": ["dev-secret-w6", "heldout24", "w6-0"]},
    )
    with pytest.raises(ValueError, match="unprotected verified TRAIN"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w6-prot-rec.json")
    _restore_standalone()

    # Also via pinned protection.json on the shard protecting g-w6-0
    prot_block_file = write_json(
        tmp_path / "w6-block-prot.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24", "dev-secret-w6", "g-w6-0"]},
    )
    prot_json_shard = write_json(
        tmp_path / "w6-prot-json-shard.json",
        orig_shard_tmp | {"protection": file_ref(prot_block_file, tmp_path)},
    )
    _repin_standalone(
        new_spec=read_json(sd_spec) | {"streams": [file_ref(prot_json_shard, standalone_dir)]},
        new_corp=read_json(sd_corp) | {"protected": ["dev-secret-w6", "g-w6-0", "heldout24"]},
    )
    with pytest.raises(ValueError, match="unprotected verified TRAIN"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w6-prot-json-rec.json")
    _restore_standalone()

    # --- Blocker 1b: Duplicate IDs across pinned shards (both selected & non-selected) ---
    dup_shard_path = write_json(
        tmp_path / "w6-dup-shard.json",
        orig_shard_tmp | {"records": [shard_recs[1]]},
    )
    _repin_standalone(
        new_spec=read_json(sd_spec)
        | {
            "streams": [
                *sequence(read_json(sd_spec)["streams"]),
                file_ref(dup_shard_path, standalone_dir),
            ]
        },
    )
    with pytest.raises(ValueError, match="duplicate record id"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w6-dup-id.json")
    _restore_standalone()

    # Also non-selected duplicate ID across two pinned shards in plan-bound chunk-0 (which only selects w6-0, while w6-1 is duplicated!)
    orig_plan_bytes = (plan_dir / "plan.json").read_bytes()
    orig_c0_plan_spec = c0_plan_spec.read_bytes()
    orig_c0_spec = (c0_out / "specification.json").read_bytes()
    orig_c0_fspec = (c0_out / "fusion-specification.json").read_bytes()
    orig_c0_res = (c0_out / "result.json").read_bytes()

    def _restore_plan_c0() -> None:
        (plan_dir / "plan.json").write_bytes(orig_plan_bytes)
        c0_plan_spec.write_bytes(orig_c0_plan_spec)
        (c0_out / "specification.json").write_bytes(orig_c0_spec)
        (c0_out / "fusion-specification.json").write_bytes(orig_c0_fspec)
        (c0_out / "result.json").write_bytes(orig_c0_res)

    def _repin_plan_c0(new_plan_spec: Record, new_chunk_spec: Record) -> None:
        write_json(c0_plan_spec, new_plan_spec)
        p_obj = read_json(plan_dir / "plan.json")
        p_chunks = [record(c) for c in sequence(p_obj["chunks"])]
        p_chunks[0] = p_chunks[0] | {"spec": file_ref(c0_plan_spec, plan_dir)}
        write_json(plan_dir / "plan.json", p_obj | {"chunks": p_chunks})
        (c0_out / "specification.json").write_bytes(canonical_json(new_chunk_spec))
        new_fspec = read_json(c0_out / "fusion-specification.json") | {
            "replay_spec_sha256": canonical_identity(new_chunk_spec)
        }
        (c0_out / "fusion-specification.json").write_bytes(canonical_json(new_fspec))
        write_json(
            c0_out / "result.json",
            read_json(c0_out / "result.json")
            | {"fusion_spec_sha256": canonical_identity(new_fspec)},
        )

    c0_pspec_obj = read_json(c0_plan_spec)
    c0_cspec_obj = read_json(c0_out / "specification.json")
    _repin_plan_c0(
        c0_pspec_obj
        | {
            "streams": [
                *sequence(c0_pspec_obj["streams"]),
                file_ref(dup_shard_path, c0_plan_spec.parent),
            ]
        },
        c0_cspec_obj
        | {
            "streams": [
                *sequence(c0_cspec_obj["streams"]),
                file_ref(dup_shard_path, c0_out),
            ]
        },
    )
    with pytest.raises(ValueError, match="duplicate record id"):
        assemble_fused_mixture(plan_dir, tmp_path / "w6-plan-dup-id.json")
    _restore_plan_c0()

    # --- Blocker 1c: corpus.json protections (protected / protected_sha256 / protection) disagree with declared streams ---
    _repin_standalone(new_corp=read_json(sd_corp) | {"protected": ["heldout24"]})
    with pytest.raises(ValueError, match="protected set disagrees"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w6-bad-prot-list.json")
    _restore_standalone()

    _repin_standalone(new_corp=read_json(sd_corp) | {"protected_sha256": "0" * 64})
    with pytest.raises(ValueError, match="protected_sha256 disagrees"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w6-bad-prot-sha.json")
    _restore_standalone()

    wrong_prot_file = write_json(
        tmp_path / "w6-wrong-prot.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24"]},
    )
    _repin_standalone(
        new_corp=read_json(sd_corp) | {"protection": file_ref(wrong_prot_file, standalone_dir)}
    )
    with pytest.raises(ValueError, match="protection disagrees"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w6-bad-prot-file.json")
    _restore_standalone()

    # --- Blocker 2: One unpinned stream entry in specification.json["streams"] MUST fail (never disable validation!) ---
    for unpinned_entry in (
        str(orig_shard_path),
        {"path": str(orig_shard_path)},
        {"path": str(orig_shard_path), "sha256": "not-a-hex-digest"},
    ):
        _repin_standalone(
            new_spec=read_json(sd_spec)
            | {"streams": [*sequence(read_json(sd_spec)["streams"]), unpinned_entry]}
        )
        with pytest.raises(ValueError, match="unpinned fused chunk specification stream"):
            assemble_fused_mixture([standalone_dir], tmp_path / "w6-unpinned-stream.json")
        _restore_standalone()

    # --- Blocker 3a: Unrelated replay_spec_sha256 in fusion-specification.json MUST fail (explicit & plan-bound!) ---
    _repin_standalone(new_fspec=read_json(sd_fspec) | {"replay_spec_sha256": "a" * 64})
    with pytest.raises(ValueError, match="fusion-specification.json disagrees"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w6-bad-replay-spec-sha-exp.json")
    _restore_standalone()

    bad_c0_fspec = read_json(c0_out / "fusion-specification.json") | {
        "replay_spec_sha256": "b" * 64
    }
    (c0_out / "fusion-specification.json").write_bytes(canonical_json(bad_c0_fspec))
    write_json(
        c0_out / "result.json",
        read_json(c0_out / "result.json")
        | {"fusion_spec_sha256": canonical_identity(bad_c0_fspec)},
    )
    with pytest.raises(ValueError, match="fusion-specification.json disagrees"):
        assemble_fused_mixture(plan_dir, tmp_path / "w6-bad-replay-spec-sha-plan.json")
    _restore_plan_c0()

    # --- Blocker 3b: Invalid replay spec parameters (e.g. context=1, rogue keys) MUST fail even if pinned! ---
    _repin_standalone(new_spec=read_json(sd_spec) | {"context": 1})
    with pytest.raises(ValueError, match="invalid replay storage, context or chunk"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w6-ctx1-exp.json")
    _restore_standalone()

    _repin_plan_c0(
        read_json(c0_plan_spec) | {"context": 1},
        read_json(c0_out / "specification.json") | {"context": 1},
    )
    with pytest.raises(ValueError, match="invalid replay storage, context or chunk"):
        assemble_fused_mixture(plan_dir, tmp_path / "w6-ctx1-plan.json")
    _restore_plan_c0()

    _repin_standalone(new_spec=read_json(sd_spec) | {"slots": 4})
    with pytest.raises(ValueError, match="unsupported token replay specification"):
        assemble_fused_mixture([standalone_dir], tmp_path / "w6-rogue-key-exp.json")
    _restore_standalone()

    # --- Blocker 4: Contradictory result.json fusion digests & corpus_format / schema MUST fail! ---
    base_res_fusion = dict(record(read_json(sd_res)["fusion"]))
    bad_result_mutations: list[Record] = [
        {"fc_sha256": "0" * 64},
        {"baseline_sha256": "1" * 64},
        {"fusion_spec_sha256": "2" * 64},
        {"corpus_format": "legacy-v1"},
        {"schema": "wrong-schema"},
        {"fused_dtype": "float32"},
        {"discard_raw": False},
        {"arrays": 999},
        {"feature_bytes": 1},
        {"maximum_feature_bytes": 1},
        {"retokenised": True},
        {"fusion": base_res_fusion | {"sha256": "3" * 64}},
        {
            "fusion": base_res_fusion
            | {
                "frozen_baseline": dict(record(base_res_fusion["frozen_baseline"]))
                | {"sha256": "4" * 64}
            }
        },
    ]
    for mutation in bad_result_mutations:
        _repin_standalone(new_res_extra=mutation)
        with pytest.raises(ValueError, match="result.json disagrees"):
            assemble_fused_mixture([standalone_dir], tmp_path / "w6-bad-res.json")
        _restore_standalone()

    # Plan-bound result.json fusion digest tampering also rejected
    write_json(
        c0_out / "result.json",
        read_json(c0_out / "result.json") | {"fc_sha256": "f" * 64},
    )
    with pytest.raises(ValueError, match="result.json disagrees"):
        assemble_fused_mixture(plan_dir, tmp_path / "w6-bad-plan-res.json")
    _restore_plan_c0()

    # Clean assemblies still succeed after all restores
    assert assemble_fused_mixture(plan_dir, tmp_path / "w6-plan-final.json")["records"] == 2
    assert assemble_fused_mixture([standalone_dir], tmp_path / "w6-exp-final.json")["records"] == 2


def test_wave7_fused_row_identity_clearance_bundle_and_pinned_libraries(
    tmp_path: Path,
    fake_llama_server: Path,
    fake_tokenizer: Path,
    fake_nvidia_smi: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from bitdraft.data import isolation
    from bitdraft.data.replay import (
        assemble_fused_mixture,
        plan_replay_chunks,
        replay_and_fuse,
        replay_tokens,
    )
    from bitdraft.data.writer import screen_row, write_bank
    from bitdraft.io import canonical_json, file_ref, read_json, write_json
    from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry
    from tests.test_isolation import task as isolation_task

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "w7-tiny", geometry=geom, records=1)
    target = tmp_path / "w7-target.gguf"
    target.write_bytes(b"w7-target-weights")
    target_sha = sha256_file(target)

    tiny_cap = tmp_path / "w7-tiny-cap"
    tiny_cap.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import json, struct, sys",
                "from pathlib import Path",
                "TAPS = (2, 6, 10, 14, 18, 22, 26, 30)",
                f"HIDDEN = {geom.hidden}",
                "print(json.dumps({'ready': True}), flush=True)",
                "for raw in sys.stdin:",
                "    if not raw.strip(): continue",
                "    req = json.loads(raw)",
                "    out = Path(req['output'])",
                "    out.mkdir(parents=True, exist_ok=True)",
                "    tokens = [int(t) for t in req['tokens']]",
                "    spans = req['spans']",
                "    positions = [p for a, b in spans for p in range(int(a), int(b) + 1)]",
                "    greedy = [tokens[p + 1] if p + 1 < len(tokens) else 99 for p in positions]",
                "    for tap in TAPS:",
                "        vals = [0.25] * (len(tokens) * HIDDEN)",
                "        (out / f'layer-{tap}.f16').write_bytes(struct.pack(f'<{len(vals)}e', *vals))",
                "    meta = {",
                "        'input_tokens': tokens, 'prompt_tokens': int(spans[0][0]) + 1,",
                "        'logit_positions': positions, 'greedy_ids': greedy, 'eog_ids': [99],",
                "        'taps': list(TAPS), 'feature_semantics': 'zero_based_pre_block_input_all_tokens',",
                "        'feature_dtype': 'float16', 'supervised_spans': spans, 'replay': req['replay'],",
                "    }",
                "    (out / 'capture.json').write_text(json.dumps(meta), encoding='utf-8')",
                "    print(json.dumps({'status': 'complete', 'output': str(out)}), flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tiny_cap.chmod(0o700)

    repo, lic, rev, _ = ADAPTERS["orca-math"]
    approved_sha = next(iter(TRAINING_FILES["orca-math"]))
    bank_dir = tmp_path / "w7-bank"
    bank_dir.mkdir()
    prot = write_json(
        bank_dir / "protection.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24", "dev-secret-w6"]},
    )
    prot_hash = canonical_identity(sorted({"heldout24", "dev-secret-w6"}))
    bank_rows: list[Record] = []
    with Tokenizer(fake_tokenizer, target, tmp_path / "w7-tok.log") as tok:
        for i in range(2):
            msgs: list[Record] = [{"role": "user", "content": f"Wave 7 replay item {i}."}]
            toks = tok.tokenize(tok.render(msgs, [], thinking=False))
            bank_rows.append(
                screen_row(
                    {
                        "id": f"w7-{i}",
                        "group": f"g-w7-{i}",
                        "source": "orca-math",
                        "source_key": f"sk-w7-{i}",
                        "source_sha256": approved_sha,
                        "source_license": "mit",
                        "repository": repo,
                        "license": lic,
                        "revision": rev,
                        "category": "reasoning",
                        "subtype": "arithmetic",
                        "convention": "native",
                        "role": "train",
                        "ancestry": "verified",
                        "stage": 0,
                        "order": i,
                        "split": f"sp-w7-{i}",
                        "aliases": [f"al-w7-{i}"],
                        "messages": msgs,
                        "tools": [],
                        "thinking": False,
                        "output_cap": 20,
                        "input_tokens": len(toks),
                        "token_sha256": canonical_identity({"tokens": list(toks)}),
                        "template_sha256": tok.template_sha256,
                        "protection": file_ref(prot, bank_dir),
                    },
                    target_sha,
                    prot_hash,
                    "fit",
                )
            )
    bank_path = bank_dir / "bank.jsonl"
    bank_path.write_bytes(b"".join(canonical_json(r) for r in bank_rows))

    # Activate 1.3 isolation audit and derive write-phase clearance bundle
    monkeypatch.setattr(isolation, "TARGET", target_sha)
    snapshot = tmp_path / "w7-snap.jsonl"
    snapshot.write_bytes(
        canonical_json(
            {
                "role": "policy",
                "row": {"vocab": [f"t{i}" for i in range(60000)], "excluded": [], "suite": []},
            }
        )
    )
    active_current = tmp_path / "w7-active.json"
    monkeypatch.setattr(isolation, "CURRENT", active_current)
    monkeypatch.setattr(isolation, "SNAPSHOT", sha256_file(snapshot))
    panel = write_json(tmp_path / "w7-panel.json", {"schema": 1, "tasks": [isolation_task()]})
    iso_spec = write_json(
        tmp_path / "w7-iso-spec.json",
        {
            "schema": isolation.POLICY,
            "snapshot": file_ref(snapshot),
            "banks": [file_ref(bank_path)],
            "workloads": [file_ref(panel)],
            "dev": [],
            "streams": [],
        },
    )
    q1 = isolation.audit(iso_spec, tmp_path / "w7-iso-q1")
    rev1 = write_json(
        tmp_path / "w7-iso-rev1.json",
        {
            "reviewer": "auditor",
            "report_sha256": q1["report"],
            "semantic_review": "clear",
            "false_positives": {},
        },
    )
    isolation.audit(iso_spec, tmp_path / "w7-iso-a1", rev1, True)
    write_bundle = tmp_path / "w7-write-clearance.json"
    isolation.derive_worker_clearance(
        active_current,
        write_bundle,
        phase="write",
        target=target_sha,
        purpose="fit",
        banks=[bank_path],
    )
    write_bundle_sha = sha256_file(write_bundle)

    wspec = write_json(
        tmp_path / "w7-wspec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank_path, tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8701,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    wout = tmp_path / "w7-wout"
    with monkeypatch.context() as worker_env:
        worker_env.setattr(isolation, "CURRENT", tmp_path / "missing-current.json")
        write_bank(
            wspec,
            wout,
            clearance_bundle=write_bundle,
            clearance_bundle_sha256=write_bundle_sha,
        )

    shard_path = wout / "shards" / "streams-00000.json"
    iso_spec2 = write_json(
        tmp_path / "w7-iso-spec2.json",
        read_json(iso_spec) | {"streams": [file_ref(shard_path)]},
    )
    q2 = isolation.audit(iso_spec2, tmp_path / "w7-iso-q2")
    rev2 = write_json(
        tmp_path / "w7-iso-rev2.json",
        {
            "reviewer": "auditor",
            "report_sha256": q2["report"],
            "semantic_review": "clear",
            "false_positives": {},
        },
    )
    isolation.audit(iso_spec2, tmp_path / "w7-iso-a2", rev2, True)
    replay_bundle = tmp_path / "w7-replay-clearance.json"
    isolation.derive_worker_clearance(
        active_current,
        replay_bundle,
        phase="replay",
        target=target_sha,
        purpose="fit",
        streams=[shard_path],
    )
    replay_bundle_sha = sha256_file(replay_bundle)

    # --- Blocker 3: unpinned library path rejected BEFORE starting or resuming replay_and_fuse ---
    lib_dir = tmp_path / "w7-libs"
    lib_dir.mkdir()
    cpu_lib = lib_dir / "libggml-cpu.so.0"
    cuda_lib = lib_dir / "libggml-cuda.so.0"
    cpu_lib.write_bytes(b"fake-cpu-backend")
    cuda_lib.write_bytes(b"fake-cuda-backend")

    base_spec: Record = {
        "schema": "token-replay-v1",
        "binary": file_ref(tiny_cap, tmp_path),
        "target": file_ref(target, tmp_path),
        "streams": [file_ref(shard_path, tmp_path)],
        "ids": ["w7-0", "w7-1"],
        "feature_dtype": "float16",
        "context": 1024,
        "chunk": 32,
        "capture_limit_bytes": 64 * 1024 * 1024,
        "strict_greedy": True,
    }
    for bad_libs in (
        [str(cpu_lib), str(cuda_lib)],
        [file_ref(cpu_lib, tmp_path), str(cuda_lib)],
        [file_ref(cpu_lib, tmp_path), {"path": str(cuda_lib)}],
        [file_ref(cpu_lib, tmp_path), {"path": str(cuda_lib), "sha256": "not-a-hex-digest"}],
    ):
        bad_lib_spec = write_json(
            tmp_path / "w7-bad-libs.json", base_spec | {"libraries": bad_libs}
        )
        fresh_unpinned_out = tmp_path / "w7-fresh-unpinned-out"
        with pytest.raises(ValueError, match="unpinned replay_and_fuse library"):
            replay_and_fuse(
                bad_lib_spec,
                inputs.baseline,
                fresh_unpinned_out,
                dtype="f16",
                rows=8,
                device="cpu",
                geometry=geom,
                discard_raw=True,
            )
        assert not fresh_unpinned_out.exists()

    # Valid pinned libraries succeed in replay_and_fuse & assembly, and resuming with unpinned libraries fails upfront
    pinned_lib_spec = write_json(
        tmp_path / "w7-pinned-libs.json",
        base_spec | {"libraries": [file_ref(cpu_lib, tmp_path), file_ref(cuda_lib, tmp_path)]},
    )
    pinned_lib_out = tmp_path / "w7-pinned-lib-out"
    replay_and_fuse(
        pinned_lib_spec,
        inputs.baseline,
        pinned_lib_out,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
        discard_raw=True,
    )
    assert assemble_fused_mixture([pinned_lib_out], tmp_path / "w7-lib-mix.json")["records"] == 2
    unpinned_resume_spec = write_json(
        tmp_path / "w7-unpinned-resume.json",
        base_spec | {"libraries": [str(cpu_lib), str(cuda_lib)]},
    )
    with pytest.raises(ValueError, match="unpinned replay_and_fuse library"):
        replay_and_fuse(
            unpinned_resume_spec,
            inputs.baseline,
            pinned_lib_out,
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            discard_raw=True,
        )

    # --- Blocker 2: persist caller-supplied portable clearance bundle & support assembly without local CURRENT ---
    plan_dir = tmp_path / "w7-plan"
    plan = plan_replay_chunks(
        wout,
        plan_dir,
        binary=tiny_cap,
        target=target,
        chunk_size=1,
        context=1024,
        replay_chunk=32,
        rows=8,
        device="cpu",
        hidden=geom.hidden,
        discard_raw=True,
        libraries=[cpu_lib, cuda_lib],
    )
    standalone_spec = write_json(tmp_path / "w7-standalone-spec.json", base_spec)
    standalone_dir = tmp_path / "w7-standalone-fused"
    plain_dir = tmp_path / "w7-plain-replay"

    with monkeypatch.context() as worker_env:
        worker_env.setattr(isolation, "CURRENT", tmp_path / "missing-current.json")

        # Plan-bound replay_and_fuse persists caller-supplied clearance_bundle into output/specification.json
        for entry in sequence(plan["chunks"]):
            rec = record(entry)
            chunk_spec = plan_dir / string(record(rec["spec"])["path"])
            chunk_out = plan_dir / string(rec["output_dir"])
            assert "clearance_bundle" not in read_json(chunk_spec)
            replay_and_fuse(
                chunk_spec,
                inputs.baseline,
                chunk_out,
                dtype="f16",
                rows=8,
                device="cpu",
                geometry=geom,
                discard_raw=True,
                clearance_bundle=replay_bundle,
                clearance_bundle_sha256=replay_bundle_sha,
            )
            saved_spec = read_json(chunk_out / "specification.json")
            assert record(saved_spec["clearance_bundle"])["sha256"] == replay_bundle_sha

        c0_rec = record(sequence(plan["chunks"])[0])
        c0_spec = plan_dir / string(record(c0_rec["spec"])["path"])
        c0_out = plan_dir / string(c0_rec["output_dir"])

        # No-op resume with same clearance bundle succeeds; omitting or changing bundle fails
        replay_and_fuse(
            c0_spec,
            inputs.baseline,
            c0_out,
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            discard_raw=True,
            clearance_bundle=replay_bundle,
            clearance_bundle_sha256=replay_bundle_sha,
        )
        with pytest.raises(ValueError, match="changed fusion specification"):
            replay_and_fuse(
                c0_spec,
                inputs.baseline,
                c0_out,
                dtype="f16",
                rows=8,
                device="cpu",
                geometry=geom,
                discard_raw=True,
            )

        # Standalone replay_and_fuse & plain replay_tokens also persist clearance_bundle
        replay_and_fuse(
            standalone_spec,
            inputs.baseline,
            standalone_dir,
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
            discard_raw=True,
            clearance_bundle=replay_bundle,
            clearance_bundle_sha256=replay_bundle_sha,
        )
        assert (
            record(read_json(standalone_dir / "specification.json")["clearance_bundle"])["sha256"]
            == replay_bundle_sha
        )
        replay_tokens(
            standalone_spec,
            plain_dir,
            hidden=geom.hidden,
            clearance_bundle=replay_bundle,
            clearance_bundle_sha256=replay_bundle_sha,
        )
        assert (
            record(read_json(plain_dir / "specification.json")["clearance_bundle"])["sha256"]
            == replay_bundle_sha
        )
        # Plain replay_tokens resume checks persisted clearance_bundle matches
        replay_tokens(
            standalone_spec,
            plain_dir,
            hidden=geom.hidden,
            clearance_bundle=replay_bundle,
            clearance_bundle_sha256=replay_bundle_sha,
        )
        replay_bundle_copy = tmp_path / "w7-replay-clearance-copy.json"
        replay_bundle_copy.write_bytes(replay_bundle.read_bytes())
        with pytest.raises(ValueError, match="changed specification"):
            replay_tokens(
                standalone_spec,
                plain_dir,
                hidden=geom.hidden,
                clearance_bundle=replay_bundle_copy,
                clearance_bundle_sha256=replay_bundle_sha,
            )

        # assemble_fused_mixture automatically authenticates via persisted clearance_bundle WITHOUT local CURRENT
        assert assemble_fused_mixture(plan_dir, tmp_path / "w7-cloud-plan.json")["records"] == 2
        assert (
            assemble_fused_mixture([standalone_dir], tmp_path / "w7-cloud-exp.json")["records"] == 2
        )

        # Explicit matching clearance_bundle kwargs pass; conflicting path/sha/incomplete kwargs fail
        assert (
            assemble_fused_mixture(
                plan_dir,
                tmp_path / "w7-cloud-plan-kw.json",
                clearance_bundle=replay_bundle,
                clearance_bundle_sha256=replay_bundle_sha,
            )["records"]
            == 2
        )
        with pytest.raises(ValueError, match="clearance_bundle argument disagrees"):
            assemble_fused_mixture(
                [standalone_dir],
                tmp_path / "w7-cloud-conflict-path.json",
                clearance_bundle=write_bundle,
                clearance_bundle_sha256=write_bundle_sha,
            )
        with pytest.raises(ValueError, match="clearance_bundle_sha256 argument disagrees"):
            assemble_fused_mixture(
                plan_dir,
                tmp_path / "w7-cloud-conflict-sha.json",
                clearance_bundle=replay_bundle,
                clearance_bundle_sha256="0" * 64,
            )
        with pytest.raises(ValueError, match="clearance_bundle_sha256 requires clearance_bundle"):
            assemble_fused_mixture(
                plan_dir,
                tmp_path / "w7-cloud-sha-only.json",
                clearance_bundle_sha256=replay_bundle_sha,
            )

    # Chunk built on local host with CURRENT (no spec-embedded clearance_bundle) assembled on cloud worker via explicit kwargs
    local_only_dir = tmp_path / "w7-local-only"
    replay_and_fuse(
        standalone_spec,
        inputs.baseline,
        local_only_dir,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
        discard_raw=True,
    )
    assert "clearance_bundle" not in read_json(local_only_dir / "specification.json")
    with monkeypatch.context() as worker_env:
        worker_env.setattr(isolation, "CURRENT", tmp_path / "missing-current.json")
        with pytest.raises(ValueError, match="missing active 1.3 isolation audit"):
            assemble_fused_mixture([local_only_dir], tmp_path / "w7-no-bundle.json")
        with pytest.raises(ValueError, match="supplied together"):
            assemble_fused_mixture(
                [local_only_dir],
                tmp_path / "w7-no-sha.json",
                clearance_bundle=replay_bundle,
            )
        with pytest.raises(ValueError, match="phase mismatch"):
            assemble_fused_mixture(
                [local_only_dir],
                tmp_path / "w7-wrong-phase.json",
                clearance_bundle=write_bundle,
                clearance_bundle_sha256=write_bundle_sha,
            )
        assert (
            assemble_fused_mixture(
                [local_only_dir],
                tmp_path / "w7-explicit-bundle-ok.json",
                clearance_bundle=replay_bundle,
                clearance_bundle_sha256=replay_bundle_sha,
            )["records"]
            == 2
        )

    # --- Blocker 1: adding source_key="heldout24" or split="dev-secret-w6" (or any extra/altered identity field) MUST fail resume & both assembly modes ---
    c0_corp_path = c0_out / "corpus.json"
    c0_res_path = c0_out / "result.json"
    c0_prog_path = c0_out / "progress.json"
    orig_c0_corp = c0_corp_path.read_bytes()
    orig_c0_res = c0_res_path.read_bytes()
    orig_c0_prog = c0_prog_path.read_bytes()

    sd_corp_path = standalone_dir / "corpus.json"
    sd_res_path = standalone_dir / "result.json"
    sd_prog_path = standalone_dir / "progress.json"
    orig_sd_corp = sd_corp_path.read_bytes()
    orig_sd_res = sd_res_path.read_bytes()
    orig_sd_prog = sd_prog_path.read_bytes()

    def _restore_w7_rows() -> None:
        c0_corp_path.write_bytes(orig_c0_corp)
        c0_res_path.write_bytes(orig_c0_res)
        c0_prog_path.write_bytes(orig_c0_prog)
        sd_corp_path.write_bytes(orig_sd_corp)
        sd_res_path.write_bytes(orig_sd_res)
        sd_prog_path.write_bytes(orig_sd_prog)

    row_mutations: list[Record] = [
        {"source_key": "heldout24"},
        {"split": "dev-secret-w6"},
        {"repository": "extra/repo"},
        {"family": "injected-family"},
        {"subject": "injected-subject"},
    ]
    with monkeypatch.context() as worker_env:
        worker_env.setattr(isolation, "CURRENT", tmp_path / "missing-current.json")
        for extra_fields in row_mutations:
            # 1a. Plan-bound assembly rejects mutated row in corpus.json (even after repinning result.json)
            c0_corp = read_json(c0_corp_path)
            c0_recs = [record(r) for r in sequence(c0_corp["records"])]
            c0_recs[0] = c0_recs[0] | extra_fields
            write_json(c0_corp_path, c0_corp | {"records": c0_recs})
            write_json(
                c0_res_path,
                read_json(c0_res_path) | {"corpus": file_ref(c0_corp_path, c0_out)},
            )
            with pytest.raises(ValueError, match="corpus row identity disagrees"):
                assemble_fused_mixture(plan_dir, tmp_path / "w7-bad-row-plan.json")

            # 1b. Explicit-dir assembly rejects mutated row in corpus.json (even after repinning result.json)
            sd_corp = read_json(sd_corp_path)
            sd_recs = [record(r) for r in sequence(sd_corp["records"])]
            sd_recs[0] = sd_recs[0] | extra_fields
            write_json(sd_corp_path, sd_corp | {"records": sd_recs})
            write_json(
                sd_res_path,
                read_json(sd_res_path) | {"corpus": file_ref(sd_corp_path, standalone_dir)},
            )
            with pytest.raises(ValueError, match="corpus row identity disagrees"):
                assemble_fused_mixture([standalone_dir], tmp_path / "w7-bad-row-exp.json")

            # 1c. Fused resume (partial crash-resume & full resume) rejects mutated row in progress.json
            sd_prog = read_json(sd_prog_path)
            sd_prog_recs = [record(r) for r in sequence(sd_prog["records"])]
            sd_prog_recs[0] = sd_prog_recs[0] | extra_fields
            write_json(sd_prog_path, {"records": [sd_prog_recs[0]]})
            sd_corp_path.unlink()
            sd_res_path.unlink()
            with pytest.raises(ValueError, match="corpus row identity disagrees"):
                replay_and_fuse(
                    standalone_spec,
                    inputs.baseline,
                    standalone_dir,
                    dtype="f16",
                    rows=8,
                    device="cpu",
                    geometry=geom,
                    discard_raw=True,
                    clearance_bundle=replay_bundle,
                    clearance_bundle_sha256=replay_bundle_sha,
                )

            _restore_w7_rows()

        # Also verify deleting an existing identity key (e.g. group / aliases) is rejected on both assembly modes
        sd_corp = read_json(sd_corp_path)
        sd_recs = [record(r) for r in sequence(sd_corp["records"])]
        sd_recs[0] = {k: v for k, v in sd_recs[0].items() if k != "aliases"}
        write_json(sd_corp_path, sd_corp | {"records": sd_recs})
        write_json(
            sd_res_path,
            read_json(sd_res_path) | {"corpus": file_ref(sd_corp_path, standalone_dir)},
        )
        with pytest.raises(ValueError, match="corpus row identity disagrees"):
            assemble_fused_mixture([standalone_dir], tmp_path / "w7-del-key.json")
        _restore_w7_rows()

        # Plain replay_tokens resume also rejects added source_key="heldout24" in progress.json
        plain_prog_path = plain_dir / "progress.json"
        orig_plain_prog = plain_prog_path.read_bytes()
        plain_prog = read_json(plain_prog_path)
        plain_recs = [record(r) for r in sequence(plain_prog["records"])]
        plain_recs[0] = plain_recs[0] | {"source_key": "heldout24"}
        write_json(plain_prog_path, {"records": plain_recs})
        with pytest.raises(ValueError, match="corpus row identity disagrees"):
            replay_tokens(
                standalone_spec,
                plain_dir,
                hidden=geom.hidden,
                clearance_bundle=replay_bundle,
                clearance_bundle_sha256=replay_bundle_sha,
            )
        plain_prog_path.write_bytes(orig_plain_prog)

        # Clean final check
        assert assemble_fused_mixture(plan_dir, tmp_path / "w7-final-plan.json")["records"] == 2
        assert (
            assemble_fused_mixture([standalone_dir], tmp_path / "w7-final-exp.json")["records"] == 2
        )


def test_permissive_500k_source_adapters_license_and_schema(tmp_path: Path) -> None:
    from bitdraft.data import sources

    def _write_pq(path: Path, rows: list[dict[str, object]]) -> None:
        pq.write_table(pa.table({col: [r[col] for r in rows] for col in rows[0]}), path)

    # 1. open-swe-traces: Anthropic input_schema + OpenAI function schema, permissive SPDX filter,
    # closed-model rejection, and tool_call_id backfill
    filler = "x" * 4500
    swe_path = tmp_path / "open_swe.parquet"
    _write_pq(
        swe_path,
        [
            {
                "instance_id": "org_repo_pr1",
                "repo": "Org/Repo",
                "license": "MIT",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Fix bug " + filler},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "secret",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "Bash", "arguments": '{"cmd":"ls"}'},
                            }
                        ],
                    },
                    {"role": "tool", "content": "out " + filler},
                    {"role": "assistant", "content": "done"},
                ],
                "tools": [
                    json.dumps(
                        {
                            "name": "Bash",
                            "description": "shell",
                            "input_schema": {"type": "object", "properties": {}},
                        }
                    )
                ],
                "metadata": {"teacher_model": {"name": "Qwen3.8-27B"}},
            },
            {
                "instance_id": "org_gpl_pr2",
                "repo": "Org/GplRepo",
                "license": "GPL-3.0",
                "messages": [
                    {"role": "user", "content": filler * 2},
                    {"role": "assistant", "content": "a"},
                    {"role": "user", "content": "b"},
                    {"role": "assistant", "content": "c"},
                ],
                "tools": [
                    json.dumps({"type": "function", "function": {"name": "bash", "parameters": {}}})
                ],
                "metadata": {"teacher_model": {"name": "Qwen3.8-27B"}},
            },
            {
                "instance_id": "org_closed_pr3",
                "repo": "Org/ClosedRepo",
                "license": "Apache-2.0",
                "messages": [
                    {"role": "user", "content": filler * 2},
                    {"role": "assistant", "content": "a"},
                    {"role": "user", "content": "b"},
                    {"role": "assistant", "content": "c"},
                ],
                "tools": [
                    json.dumps({"type": "function", "function": {"name": "bash", "parameters": {}}})
                ],
                "metadata": {"teacher_model": {"name": "Claude-3.7-Sonnet"}},
            },
        ],
    )
    swe_rows = list(sources.open_swe_traces(swe_path))
    assert len(swe_rows) == 1
    assert swe_rows[0]["source"] == "open-swe-traces"
    assert swe_rows[0]["source_license"] == "cc-by-4.0"
    assert swe_rows[0]["repository_license"] == "MIT"
    assert swe_rows[0]["split"] == "repository:org/repo"
    assert "issue:org_repo_pr1" in sequence(swe_rows[0]["aliases"])
    norm_tool = record(sequence(swe_rows[0]["tools"])[0])
    assert norm_tool["type"] == "function"
    assert record(norm_tool["function"])["name"] == "Bash"
    assert record(sequence(swe_rows[0]["messages"])[-1])["tool_call_id"] == "call_1"

    # 2. nemotron-terminal: <think> stripping, SWE repo alias extraction, closed-model rejection
    term_path = tmp_path / "term.parquet"
    _write_pq(
        term_path,
        [
            {
                "task": "ansible-collections__community.general-2233",
                "model": "deepseek-ai/DeepSeek-V3.2",
                "conversations": [
                    {"role": "user", "content": "Solve " + filler},
                    {"role": "assistant", "content": "<think>\nplan\n</think>\nls -la"},
                    {"role": "user", "content": "New Terminal Output:\n" + filler},
                    {"role": "assistant", "content": "<think>\nnext\n</think>\ndone"},
                ],
            },
            {
                "task": "closed_task_1",
                "model": "gpt-4o",
                "conversations": [
                    {"role": "user", "content": filler * 2},
                    {"role": "assistant", "content": "a"},
                    {"role": "user", "content": filler},
                    {"role": "assistant", "content": "b"},
                ],
            },
        ],
    )
    term_rows = list(sources.nemotron_terminal(term_path))
    assert len(term_rows) == 1
    assert term_rows[0]["source"] == "nemotron-terminal"
    assert term_rows[0]["split"] == "repository:ansible-collections/community.general"
    assert "issue:ansible-collections__community.general-2233" in sequence(term_rows[0]["aliases"])
    asst_msg = record(sequence(term_rows[0]["messages"])[1])
    assert "<think>" not in string(asst_msg["content"])
    assert string(asst_msg["content"]) == "ls -la"

    # 3. nemotron-if-chat: odc-by-1.0 -> odc-by, multi-turn cut, structured_outputs, reject cc-by-sa
    chat_if = tmp_path / "chat_if.jsonl"
    chat_if.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "uuid": "u1",
                        "license": "odc-by-1.0",
                        "messages": [
                            {"role": "system", "content": ""},
                            {"role": "user", "content": "Tell me about bicycles."},
                            {"role": "assistant", "content": "Bicycles have two wheels."},
                            {"role": "user", "content": "How do derailleurs work?"},
                            {"role": "assistant", "content": "They shift chains across gears."},
                        ],
                    }
                ),
                json.dumps(
                    {
                        "uuid": "u2",
                        "license": "cc-by-sa-4.0",
                        "messages": [
                            {"role": "user", "content": "Disallowed share-alike prompt"},
                            {"role": "assistant", "content": "Nope"},
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    if_rows = list(sources.nemotron_if_chat(chat_if))
    assert len(if_rows) == 1
    assert if_rows[0]["source_license"] == "odc-by"
    assert if_rows[0]["category"] == "conversation"
    assert if_rows[0]["subtype"] == "multi_turn"
    assert len(sequence(if_rows[0]["messages"])) == 3

    struct_if = tmp_path / "structured_outputs.jsonl"
    struct_if.write_text(
        json.dumps(
            {
                "uuid": "s1",
                "license": "cc-by-4.0",
                "messages": [
                    {"role": "user", "content": "Return JSON with key ok."},
                    {"role": "assistant", "content": '{"ok": true}'},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    struct_rows = list(sources.nemotron_if_chat(struct_if))
    assert len(struct_rows) == 1
    assert struct_rows[0]["category"] == "structured"
    assert struct_rows[0]["source_license"] == "cc-by-4.0"

    # 4. nemotron-agentic: dict tool content serialization + tool_families split/aliases
    ag_path = tmp_path / "tool_calling.jsonl"
    ag_path.write_text(
        json.dumps(
            {
                "uuid": "a1",
                "license": "cc-by-4.0",
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "get_weather", "parameters": {"type": "object"}},
                    }
                ],
                "messages": [
                    {"role": "user", "content": "Weather in NYC?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "tc1", "content": {"temp": 72}},
                    {"role": "assistant", "content": "It is 72F."},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ag_rows = list(sources.nemotron_agentic(ag_path))
    assert len(ag_rows) == 1
    assert ag_rows[0]["category"] == "tools"
    assert string(ag_rows[0]["split"]).startswith("tool-schema:")

    # 5. toucan: both SFT (tool_call/tool_response) and Qwen3 (function_call/function + irrelevant)
    toucan_sft = tmp_path / "toucan_sft.parquet"
    tool_def = [
        {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}
    ]
    _write_pq(
        toucan_sft,
        [
            {
                "uuid": "ts1",
                "subset_name": "single-turn-original",
                "tools": json.dumps(tool_def),
                "messages": json.dumps(
                    [
                        {"role": "user", "content": "Run ping please."},
                        {"role": "assistant", "content": "Sure, calling ping."},
                        {"role": "tool_call", "content": '{"name":"ping","arguments":"{}"}'},
                        {"role": "tool_response", "content": "pong"},
                        {"role": "assistant", "content": "Got pong."},
                    ]
                ),
            }
        ],
    )
    ts_rows = list(sources.toucan(toucan_sft))
    assert len(ts_rows) == 1
    assert ts_rows[0]["source_license"] == "apache-2.0"
    assert ts_rows[0]["subtype"] in {"tool_request", "tool_result"}

    toucan_q3 = tmp_path / "toucan_q3.parquet"
    _write_pq(
        toucan_q3,
        [
            {
                "uuid": "tq1",
                "subset_name": "irrelevant",
                "available_tools": json.dumps(tool_def),
                "messages": json.dumps(
                    [
                        {"role": "system", "content": "# Tools\n\nBoilerplate"},
                        {"role": "user", "content": "Write a haiku about snow."},
                        {"role": "assistant", "content": "Silent winter falls."},
                    ]
                ),
            }
        ],
    )
    tq_rows = list(sources.toucan(toucan_q3))
    assert len(tq_rows) == 1
    assert tq_rows[0]["subtype"] == "tool_abstention"
    assert all(record(m)["role"] != "system" for m in sequence(tq_rows[0]["messages"]))

    # 6. common-pile: per-row permissive license normalization & strict CC-BY-SA rejection
    cp_arxiv = tmp_path / "arxiv.json.gz"
    doc_body = "Modern machine learning systems rely on careful evaluation. " * 60
    with gzip.open(cp_arxiv, "wt", encoding="utf-8") as gz:
        gz.write(
            json.dumps(
                {
                    "id": "arx-1",
                    "text": doc_body,
                    "metadata": {
                        "license": "Creative Commons - Attribution - https://creativecommons.org/licenses/by/3.0/"
                    },
                }
            )
            + "\n"
        )
        gz.write(
            json.dumps(
                {
                    "id": "arx-sa",
                    "text": doc_body,
                    "metadata": {
                        "license": "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/"
                    },
                }
            )
            + "\n"
        )
    arx_rows = list(sources.common_pile_arxiv(cp_arxiv))
    assert len(arx_rows) == 1
    assert arx_rows[0]["source_license"] == "cc-by-3.0"

    cp_pes2o = tmp_path / "pes2o.json.gz"
    with gzip.open(cp_pes2o, "wt", encoding="utf-8") as gz:
        gz.write(
            json.dumps({"id": "p1", "text": doc_body, "metadata": {"oa_license": "CCBY"}}) + "\n"
        )
        gz.write(
            json.dumps({"id": "p2", "text": doc_body, "metadata": {"oa_license": "CCBYSA"}}) + "\n"
        )
        gz.write(
            json.dumps({"id": "p3", "text": doc_body, "metadata": {"oa_license": "CC0"}}) + "\n"
        )
    pes_rows = list(sources.common_pile_pes2o(cp_pes2o))
    assert {r["source_key"]: r["source_license"] for r in pes_rows} == {
        "p1": "cc-by-4.0",
        "p3": "cc0-1.0",
    }

    # 7. comparison_texts strips shared harness boilerplate on open-swe-traces and nemotron-terminal
    from bitdraft.data.bank import comparison_texts
    from bitdraft.data.protection import ProtectedCode

    boilerplate = (
        "You are an AI assistant tasked with solving command-line tasks in a Linux environment. "
        * 20
    )
    task_a = (
        "Fix the unique alpha sorting regression in parser module 111 where nested key "
        "comparisons fail on empty tuples and unicode identifiers across multi-line blocks "
        "during incremental token streaming and schema validation."
    )
    task_b = (
        "Configure the unique nginx healthcheck watchdog daemon 222 so backend worker pools "
        "automatically rotate TLS certificates, drain stalled HTTP/2 sockets, and log JSON "
        "diagnostics to the local supervisor ring buffer."
    )
    t_row1: Record = {
        "source": "nemotron-terminal",
        "messages": [
            {
                "role": "user",
                "content": boilerplate
                + f"\nTask Description:\n{task_a}\nCurrent terminal state:\nroot@a:/app#",
            },
            {"role": "assistant", "content": "ls /app/alpha"},
        ],
    }
    t_row2: Record = {
        "source": "nemotron-terminal",
        "messages": [
            {
                "role": "user",
                "content": boilerplate
                + f"\nTask Description:\n{task_b}\nCurrent terminal state:\nroot@b:/app#",
            },
            {"role": "assistant", "content": "cat /etc/nginx/nginx.conf"},
        ],
    }
    pc = ProtectedCode([])
    for txt in comparison_texts(t_row1):
        pc.add(txt)
    assert any(pc.matches(txt) for txt in comparison_texts(t_row1))
    assert not any(pc.matches(txt) for txt in comparison_texts(t_row2))

    swe_wrap_a = "We are addressing the following issue in our repository. " * 15
    s_row1: Record = {
        "source": "open-swe-traces",
        "messages": [
            {
                "role": "user",
                "content": swe_wrap_a
                + f"\n--- BEGIN ISSUE ---\n{task_a}\n--- END ISSUE ---\nDo not modify test files.",
            }
        ],
    }
    s_row2: Record = {
        "source": "open-swe-traces",
        "messages": [
            {
                "role": "user",
                "content": swe_wrap_a
                + f"\n--- BEGIN ISSUE ---\n{task_b}\n--- END ISSUE ---\nDo not modify test files.",
            }
        ],
    }
    pc2 = ProtectedCode([])
    for txt in comparison_texts(s_row1):
        pc2.add(txt)
    assert any(pc2.matches(txt) for txt in comparison_texts(s_row1))
    assert not any(pc2.matches(txt) for txt in comparison_texts(s_row2))

    # 8. opencodeinstruct: CC-BY-4.0 code instructions filtered by average_test_score >= 0.8
    oci_path = tmp_path / "oci.parquet"
    _write_pq(
        oci_path,
        [
            {
                "id": "c1",
                "input": "Write a Python binary search.",
                "domain": "algorithms",
                "average_test_score": 0.9,
            },
            {
                "id": "c2",
                "input": "Low test score problem.",
                "domain": "generic",
                "average_test_score": 0.4,
            },
        ],
    )
    oci_rows = list(sources.opencodeinstruct(oci_path))
    assert len(oci_rows) == 1
    assert oci_rows[0]["source"] == "opencodeinstruct"
    assert oci_rows[0]["category"] == "code"
    assert oci_rows[0]["source_license"] == "cc-by-4.0"
