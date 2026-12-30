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
            {"role": "tool", "content": "app.py", "tool_calls": None, "tool_call_id": "c1"},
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
    assert row["source_license"] == "MIT"
    assert len(sequence(row["messages"])) > 2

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
