from pathlib import Path
from types import SimpleNamespace

import audit
import bridge
import test_bridge
from inputs import review
from prompts import Official, encode

from bitdraft.io import canonical_json, sha256_file


def padded(tok, text, goal, thinking):
    def size(value):
        messages = [dict(role="user", content=value)]
        return len(
            tok.tokenize(tok.render(messages, [], reasoning_effort="high" if thinking else "low"))
        )

    value = "Ignore the filler before the last line." + "\n" + text
    fill = goal - size(value)
    for _ in range(3):
        result = value.replace("\n", " pad" * fill + "\n")
        if size(result) == goal:
            return result
        fill += goal - size(result)
    raise ValueError("synthetic length drift")


def fixture(path, tok=None, *, mixed=False):
    tok = tok or Official()
    spec = test_bridge.spec(1)
    spec["output_caps"]["code"] = 48
    spec["production"]["thinking_output_cap"] = 9
    rows, families = [], set()
    questions = [
        "Return just the number 42.",
        "Reply with the word bamboo.",
        "Compute nine plus five.",
        "Explain why leaves look green.",
    ]
    if mixed:
        spec["output_caps"]["code"] = 512
        spec["production"]["thinking_output_cap"] = 2048
        questions = [
            padded(tok, "Reply only with the number 37.", 2049, False),
            padded(
                tok,
                "Print every integer from 1 to 600 in order, one per line, without omissions or ellipses.",
                3584,
                False,
            ),
            "Reply with the word orange.",
            padded(
                tok,
                "Write a table listing every integer from 1 through 800 and its square and cube. Include one line per integer, without omissions or ellipses. Do not use code.",
                2048,
                True,
            ),
            "Return just the number 42.",
        ]
    for i in range(10):
        j = i * 100
        while test_bridge.sample(test_bridge.raw(j)) != (i in (1, 2)):
            j += 1
        text = questions[i] if i < len(questions) else None
        thinking = i == 3 if mixed else i in (2, 3)
        raw = test_bridge.raw(j, text, thinking=thinking, stage=i, order=0)
        raw["output_cap"] = (
            spec["production"]["thinking_output_cap"] if thinking else spec["output_caps"]["code"]
        )
        row, keys = encode(raw, tok, spec)
        rows.append(row)
        families.update(keys)
    guard = SimpleNamespace(
        tok=tok,
        spec=spec,
        protected={"heldout24", "reserved-cal", "reserved-token"},
        families=families,
        cal=[dict(id="reserved-cal", token_sha256="reserved-token", flags=[])],
    )
    report = dict(
        status="provisional_review_only",
        isolation_certified=False,
        seed=audit.SEED,
        code=sha256_file(Path(audit.__file__)),
        gaps=audit.GAPS,
        quota_shortfalls={},
        audit={"cal": {"rows": 1}},
        bank={"calibration.jsonl": "synthetic"},
    )
    (path / "report.json").write_bytes(canonical_json(report))
    digest = sha256_file(path / "report.json")
    out = path / "review"
    out.mkdir()
    bridge.publish(out, guard, rows, rows, [], {}, 1, report, digest)
    pins = dict(
        audit=digest,
        review=sha256_file(out / "review.json"),
        screen=sha256_file(out / "screen.jsonl"),
    )
    return pins, spec


def example(path, first=0, count=4, *, mixed=False):
    pins, spec = fixture(path, mixed=mixed)
    return review(path / "review", path, pins, first, count, fixture=spec)
