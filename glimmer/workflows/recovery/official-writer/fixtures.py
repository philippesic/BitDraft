from pathlib import Path
from types import SimpleNamespace

import audit
import bridge
import test_bridge
from prompts import Official, encode

from bitdraft.io import canonical_json, sha256_file
from inputs import review


def fixture(path, tok=None):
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
    for i in range(10):
        j = i * 100
        while test_bridge.sample(test_bridge.raw(j)) != (i in (1, 2)):
            j += 1
        text = questions[i] if i < len(questions) else None
        raw = test_bridge.raw(j, text, thinking=i in (2, 3), stage=i, order=0)
        raw["output_cap"] = 9 if raw["thinking"] else 48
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


def example(path, first=0, count=4):
    pins, spec = fixture(path)
    return review(path / "review", path, pins, first, count, fixture=spec)
