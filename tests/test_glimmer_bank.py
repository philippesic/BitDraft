from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from bitdraft.cli import main
from bitdraft.data import isolation
from bitdraft.glimmer.data.template import GlimmerTemplateRenderer, NativeGlimmerTokenizer
from bitdraft.io import canonical_json, sha256_file
from tools.glimmer_bank import Candidate, nested, quotas, signatures, task_texts
from tools.glimmer_review import WRAPPERS, Reference, Row, body, decision, terminal_task, tool_hit
from tools.glimmer_verify import verify_files


def prompt(text: str) -> Row:
    return dict(
        id="r1",
        group="g1",
        role="train",
        source="nemotron-code",
        source_key="x",
        source_license="cc-by-4.0",
        category="code",
        subtype="generation",
        input_tokens=12,
        output_cap=512,
        token_sha256="a" * 64,
        prompt_sha256="c" * 64,
        messages=[dict(role="user", content=text)],
        tools=[],
        aliases=[],
    )


def test_bank_cli_fails_closed(tmp_path: Path) -> None:
    f = tmp_path / "rows.jsonl"
    dest = tmp_path / "report.json"
    ok = prompt("Write a function that sums integers.")
    duplicate = ok | dict(id="r2", group="g2", token_sha256="b" * 64)
    for rows in [
        [ok],
        [],
        [ok, duplicate],
        [ok | dict(input_tokens=0)],
        [ok | dict(output_cap=-1)],
        [ok | dict(aliases=["held-out-24"])],
    ]:
        f.write_bytes(b"".join(canonical_json(r) for r in rows))
        success = rows == [ok]
        assert main(["bank-audit", str(f), str(dest)]) == (0 if success else 2)
        assert json.loads(dest.read_bytes())["status"] == ("passed" if success else "rejected")


def test_tool_type_only_does_not_identify_a_task() -> None:
    atom = "protected destination with unusual bronze windows"
    guard = Reference(isolation.identity_keys({"text": "function"}), {"function", atom}, [])
    row = prompt("A different test question") | dict(category="tools", source="toolace")
    call: Row = dict(type="function", function=dict(name="f1", arguments={"place": "orchard"}))
    row["messages"].extend(
        [dict(role="assistant", content="", tool_calls=[call]), dict(role="tool", content="plums")]
    )
    flags = {"protected_identity", "exact"}
    assert decision(row, flags, set(), guard) == "tool"
    for hard in (
        "sensitive",
        "blocked_marker",
        "control",
        "duplicate",
        "excluded_source",
        "unrenderable_tool",
    ):
        assert decision(row, flags | {hard}, set(), guard) == "blocked"
    for value in ("function", atom):
        call["function"]["arguments"] = json.dumps({"place": value})
        assert tool_hit(row, guard)
    call["function"]["arguments"] = {}
    row["messages"][0]["content"] = "function"
    assert tool_hit(row, guard)
    row["messages"][0]["content"] = "unrelated"
    assert tool_hit(row, Reference({"g1"}, set(), []))


def test_structure_preserves_payload_and_never_releases_unknown_layouts() -> None:
    wrapper = WRAPPERS["common-pile-news"]
    protected = " ".join(
        [
            "This archived article describes an oak tree growing in an unusual location beside a church and containing an old carving."
        ]
        * 4
    )
    safe = " ".join(
        ["A different story discusses the pricing and publication of technical books about trains."]
        * 4
    )
    guard = Reference(set(), {wrapper + protected}, [])
    row = prompt(wrapper + safe) | dict(category="structured", source="common-pile-news")
    assert body(row) == safe
    assert decision(row, {"word_span", "embedded"}, set(), guard) == "document"
    row["messages"][0]["content"] = wrapper + protected
    assert decision(row, {"word_span", "embedded"}, set(), guard) == "blocked"
    row["messages"][0]["content"] = safe
    with pytest.raises(ValueError, match="wrapper"):
        body(row)
    row["source"] = "nemotron-terminal"
    row["category"] = "agentic"
    row["messages"] += [
        dict(role="assistant", content="action"),
        dict(role="user", content="output"),
    ]
    with pytest.raises(ValueError, match="wrapper"):
        terminal_task(row)
    assert decision(row, {"near", "embedded", "word_span"}, {"eval:1"}, guard) == "blocked"


def test_nested_windows_and_mutation(tmp_path: Path) -> None:
    spec = dict(quotas={"code/*": 1000}, thinking={"code": 0.2})
    pool = [
        Candidate(i, i, cell, 10, "", "", ("code", "", 0, i, str(i)), "original")
        for cell, count in quotas(spec, 3000).items()
        for i in range(count)
    ]
    draw = nested(pool, spec, 1000)
    assert len(draw) == 1000 and set(draw) <= set(pool)
    assert sum(c.cell[1] for c in draw) == 200
    assert sum(c.cell[2] for c in draw) == 250
    with pytest.raises(ValueError, match="shortfall"):
        nested(draw, spec, 3000)
    f = tmp_path / "manifest.json"
    f.write_bytes(b"{}")
    digest = sha256_file(f)
    f.write_bytes(b'{"files": {}}')
    with pytest.raises(ValueError, match="pin mismatch"):
        verify_files(tmp_path, digest)
    left = prompt(" ".join("item" + str(i) for i in range(30)))
    right = prompt("Preface " + left["messages"][0]["content"] + " end.")
    assert task_texts(left) != task_texts(right)
    assert signatures(left) & signatures(right)


def test_native_bos_and_exact_template(tmp_path: Path) -> None:
    renderer = GlimmerTemplateRenderer()
    child = tmp_path / "native"
    template = tmp_path / "template"
    child.write_text(f"""#!{sys.executable}
import json,sys
print(json.dumps(dict(ready=True,template=open(sys.argv[1]).read())),flush=True)
for line in sys.stdin:
    r=json.loads(line)
    ids=[200000,200022] if r['add_special'] is False and r['text']=='normal' else [200000,200000,200022]
    print(json.dumps(dict(tokens=ids,n_tokens=len(ids))),flush=True)
""")
    child.chmod(0o700)
    template.write_text(renderer.template_source.removesuffix("\n"))
    with NativeGlimmerTokenizer(child, template, tmp_path / "test.log", renderer) as tok:
        assert tok.tokenize("normal") == (200000, 200022)
        with pytest.raises(ValueError, match="one leading BOS"):
            tok.tokenize("double")
    template.write_text(renderer.template_source + " ")
    with pytest.raises(ValueError, match="differs from pinned"):
        NativeGlimmerTokenizer(child, template, tmp_path / "negative.log", renderer)


def test_versioned_files_require_real_nested_prefixes(tmp_path: Path) -> None:
    from tools.glimmer_bank import LEDGER, PROTECTION, SOURCES, TOKEN_ROWS
    from tools.glimmer_review import REPORT
    from tools.glimmer_tokens import TRAIN
    from tools.glimmer_verify import FILES

    manifest = tmp_path / "manifest.json"

    def seal() -> str:
        files = {name: sha256_file(tmp_path / name) for name in FILES}
        manifest.write_bytes(
            canonical_json(
                dict(
                    files=files,
                    schema="glimmer-candidates-v2",
                    prior=REPORT,
                    train_input=TRAIN,
                    protection=PROTECTION,
                    sources=SOURCES,
                    decisions=LEDGER,
                    token_rows=TOKEN_ROWS,
                    historical_isolation=False,
                    generated_answers=False,
                )
            )
        )
        return sha256_file(manifest)

    for name in FILES:
        (tmp_path / name).write_bytes(b"{}\n")
    (tmp_path / "train.jsonl").write_bytes(b"{}\n" * 100000)
    for n in (1000, 3000, 10000):
        (tmp_path / f"screen-{n}.jsonl").write_bytes(b"{}\n" * n)
    pin = seal()
    verify_files(tmp_path, pin)
    (tmp_path / "screen-3000.jsonl").write_bytes(b"[]\n" * 3000)
    with pytest.raises(ValueError, match="pin mismatch"):
        verify_files(tmp_path, pin)
    with pytest.raises(ValueError, match="prefix drift"):
        verify_files(tmp_path, seal())
    (tmp_path / "train.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="train size"):
        verify_files(tmp_path, seal())
