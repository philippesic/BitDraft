from __future__ import annotations

from pathlib import Path

import pytest

from bitdraft.data.protection import canonical_identity
from bitdraft.io import canonical_json, sha256_bytes
from tools.glimmer_answers import Exclusions, audit
from tools.glimmer_refill import cell, checkable, choose, rank
from tools.glimmer_review import Row

PIECES = {
    99: " ",
    1: " to=user",
    2: " to=self",
    3: "assistant",
    4: " to=lookup",
    5: "private answer",
    6: " ok",
    7: "plan",
    8: ".",
    9: "\ufffd",
    10: '{"topic":"a","methods":[],"findings":[]}',
    11: "private extra " + " ".join(f"v{i}" for i in range(30)),
    12: "<atem:function_calls></atem:function_calls>",
    200007: "<|eom|>",
    200022: "<|start|>",
    200023: "<|message|>",
}
PROMPT = [200000, 19, 20]
USER = [1, 200023, 5, 6]
THINK = [2, 200023, 7, 200007, 200022, 3]


def decode(ids: list[int]) -> str:
    return "".join(PIECES.get(i, "?") for i in ids)


def example(
    index: int,
    ids: list[int],
    *,
    sampled: bool = False,
    thinking: bool = False,
    cap: int = 512,
    domain: str = "code",
) -> tuple[Row, Row]:
    source: Row = dict(
        id=f"r{index}", group=f"g{index}", category=domain, thinking=thinking, output_cap=cap
    )
    if sampled:
        source["sampling"] = dict(seed=42, top_p=0.9, temperature=0.7)
    row = source | dict(
        sampling=source.get("sampling"),
        input_tokens=PROMPT + ids,
        prompt_tokens=len(PROMPT),
        generated_tokens=ids,
        text=decode(ids),
        greedy_ids=ids + [200008],
        stop_type="eos",
        logit_positions=list(range(len(PROMPT) - 1, len(PROMPT) + len(ids))),
    )
    source.update(
        input_tokens=len(PROMPT),
        token_sha256=canonical_identity({"tokens": PROMPT}),
        source="common-pile-arxiv",
        messages=[dict(content="private prompt")],
        tools=[],
    )
    return source, row


def seal(root: Path, index: int, row: Row) -> Path:
    folder = root / f"{index:06d}"
    folder.mkdir()
    raw = canonical_json(row)
    (folder / "row.json").write_bytes(raw)
    (folder / "row.sha256").write_text(sha256_bytes(raw) + "\n")
    return folder


def test_answer_distribution_and_causal_labels(tmp_path: Path) -> None:
    a, r = example(0, USER, cap=4)
    r.update(stop_type="limit", greedy_ids=USER + [42])
    b, s = example(1, THINK + USER, sampled=True, thinking=True, cap=16, domain="writing")
    s["greedy_ids"][1] = 77
    s["greedy_ids"][-1] = 78
    s["next_id"] = 200008
    seal(tmp_path, 0, r)
    seal(tmp_path, 1, s)
    report = audit(tmp_path, [a, b], decode, Exclusions([]))
    assert report["complete"] and not report["quarantine"]
    assert report["issue_counts"] == {"at_limit": 1}
    assert b"private" not in canonical_json(report)
    groups = report["usable"]
    assert groups["all"]["generated"] == 14
    assert groups["all"]["d3_labels"] == 24
    assert groups["sampled"]["d3_greedy_matching_windows"] == 6
    assert groups["all"]["d3_masked_anchors"] == 6
    assert groups["all"]["d3_groups64"] == 2
    assert groups["all"]["cap_utilization"] == 0.7
    assert groups["code"]["d3_windows"] == 1
    assert groups["code"]["d3_windows_vs_cap_pp"] == pytest.approx(-7.5)
    assert groups["writing/sampled/thinking"]["greedy_differences"] == 1
    assert groups["thinking"]["reasoning_tokens"] == 1
    assert groups["thinking"]["user_tokens"] == 2
    assert groups["greedy"]["limit"] == groups["sampled"]["eos"] == 1


@pytest.mark.parametrize(
    ("change", "issue"),
    [
        (dict(id="wrong"), "source_id"),
        (dict(group="wrong"), "source_group"),
        (dict(category="writing"), "source_category"),
        (dict(thinking=0), "source_thinking"),
        (dict(sampling={}), "source_sampling"),
        (dict(output_cap=17), "source_output_cap"),
        (dict(target="wrong"), "provenance"),
        (dict(input_tokens=[200000, 18, 20] + USER), "prompt_hash"),
        (dict(input_tokens=PROMPT + USER[:-1] + [7]), "answer_suffix"),
        (dict(logit_positions=[3, 4, 5, 6, 7]), "logit_alignment"),
        (dict(greedy_ids=USER), "logit_alignment"),
        (dict(greedy_ids=[8, 200023, 5, 6, 200008]), "greedy_mismatch"),
        (dict(greedy_ids=USER + [1]), "stop_token"),
        (dict(greedy_ids=USER + [202048]), "token_range"),
        (dict(stop_type="limit"), "stop_length"),
        (dict(text="private forgery"), "detokenization"),
        (dict(prompt_tokens=True), "malformed_record"),
    ],
)
def test_resealed_invalid_record(tmp_path: Path, change: Row, issue: str) -> None:
    source, row = example(0, USER)
    seal(tmp_path, 0, row | change)
    report = audit(tmp_path, [source], decode, Exclusions([]))
    assert report["invalid"] == report["quarantine"] == [0]
    assert report["issue_counts"] == {issue: 1}
    assert report["observed"]["all"]["rows"] == 0
    assert b"private" not in canonical_json(report)


def test_missing_and_damaged_rows(tmp_path: Path) -> None:
    rows = []
    for i in range(6):
        source, row = example(i, USER)
        rows.append(source)
        if i in (1, 5):
            continue
        path = seal(tmp_path, i, row)
        if i == 2:
            (path / "row.json").write_bytes(b"{}")
        if i == 3:
            (path / "row.sha256").unlink()
    report = audit(tmp_path, rows, decode, Exclusions([]))
    assert not report["complete"] and report["retained"] == 2
    assert report["holes"] == [1] and report["missing"] == [1, 5]
    assert report["invalid"] == [2, 3]
    assert report["issue_counts"] == {"checksum": 2}
    assert report["observed"]["all"]["cap"] == 1024


def test_quality_quarantine_and_exclusions(tmp_path: Path) -> None:
    examples = [
        [],
        USER[:3],
        [2, 200023, 7, 6],
        [1, 200023] + [5] * 40,
        [1, 200023] + [8] * 12,
        [1, 200023, 9, 6],
        USER + [200008],
        USER + [201818],
        [1, 200023, 11, 6],
        USER + [200022],
    ]
    rows = []
    for i, ids in enumerate(examples):
        source, row = example(i, ids)
        seal(tmp_path, i, row)
        rows.append(source)
    guard = Exclusions([" ".join(f"V{i}" for i in range(24))])
    report = audit(tmp_path, rows, decode, guard)
    assert report["retained"] == 0
    assert report["issue_counts"] == dict(
        empty=1,
        no_d3_window=2,
        no_final_answer=1,
        repetition=1,
        degenerate=1,
        invalid_text=1,
        answer_control=2,
        protected_text=1,
        malformed_route=1,
    )
    assert report["observed"]["all"]["rows"] == 8
    assert report["usable"]["all"]["generated_share"] is None


def test_json_tools_and_duplicate_final(tmp_path: Path) -> None:
    rows = []
    for i, (domain, ids) in enumerate(
        [
            ("structured", USER),
            ("structured", [1, 200023, 10, 99]),
            ("tools", [4, 200023, 12, 6]),
            ("tools", [4, 200023, 12, 6]),
            ("writing", [1, 200023, 11, 6]),
            ("writing", THINK + [1, 200023, 11, 6]),
        ]
    ):
        source, row = example(i, ids, domain=domain)
        if i == 3:
            source["tools"] = [dict(function=dict(name="lookup"))]
        rows.append(source)
        seal(tmp_path, i, row)
    report = audit(tmp_path, rows, decode, Exclusions([]))
    assert report["quarantine"] == [0, 2, 5]
    assert report["issue_counts"] == dict(invalid_json=1, unknown_tool=1, duplicate_final=1)
    assert report["usable"]["tools"]["tool_segments"] == 1


def test_refill_matches_verified_formats_and_modes() -> None:
    row: Row = dict(
        category="structured",
        messages=[dict(role="user", content="Output JSON")],
        subtype="structured_output",
        thinking=True,
        output_cap=2048,
        input_tokens=430,
        source="chat",
        convention="direct",
    )
    assert checkable(row)
    for fmt in ("XML", "YAML", "YAML or JSON"):
        assert not checkable(dict(row, messages=[dict(content=fmt)]))
    assert not checkable(dict(category="tools", tools=[]))
    assert checkable(dict(category="tools", tools=[dict(name="look_up")]))
    assert cell(row) != cell(dict(row, sampling={}))
    assert cell(row) != cell(dict(row, thinking=False))
    options = {4000: rank(dict(row, input_tokens=453)), 4001: rank(dict(row, source="news"))}
    assert choose(row, options) == 4000
    assert choose(row, options, retries=2) == 4001
    extraction = dict(row, subtype="extraction")
    mixed = {4000: rank(extraction), 4001: rank(dict(row, input_tokens=500))}
    assert choose(extraction, mixed, retries=4) == 4000
    assert choose(extraction, mixed, retries=5) == 4001
    with pytest.raises(ValueError, match="exhausted"):
        choose(row, {})


def test_capped_reasoning_is_draft_only(tmp_path: Path) -> None:
    valid = [2, 200023, 7, 6, 7, 6]
    blocked = [2, 200023, 11, 6]
    examples = [
        valid,
        valid,
        valid,
        [2, 200023, 7],
        [2, 200023] + [7] * 48,
        blocked,
        [2, 200023, 99, 99],
        THINK + [2, 200023, 7, 7],
        valid,
        valid,
    ]
    rows = []
    indices = [5, 3001, 1, 7, 3, 12, 4, 88, 21, 1111]
    for j, (i, ids) in enumerate(zip(indices, examples, strict=True)):
        source, row = example(i, ids, cap=len(ids), thinking=j == 0, sampled=j in (1, 8))
        if j != 2:
            row.update(stop_type="limit", greedy_ids=ids + [42])
        if j == 1:
            row["next_id"] = 41
        if j == 9:
            row["next_id"] = 200008
        seal(tmp_path, i, row)
        rows.append(source)
    report = audit(tmp_path, rows, decode, Exclusions([PIECES[11]]), indices=indices)
    assert report["draft_only"] == [0, 1]
    assert report["answer_quarantine"] == list(range(10))
    assert report["quarantine"] == list(range(2, 10))
    assert report["invalid"] == [9]
    assert report["issue_counts"]["protected_text"] == 1
    assert report["usable"]["all"]["d3_windows"] == 6
    assert report["usable"]["all"]["d3_masked_anchors"] == 6
    assert report["usable"]["all"]["d3_labels"] == 18
    assert report["usable"]["sampled"]["rows"] == 1
    with pytest.raises(ValueError, match="distinct"):
        audit(tmp_path, rows[:2], decode, Exclusions([]), indices=[5, 5])
