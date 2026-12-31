import json
import tempfile
import unittest
from pathlib import Path

import audit as a


def row(i, text=None, **extra):
    key = a.digest(str(i))
    r = (
        dict(
            id="test-" + key,
            group="g" + key,
            source_key=key,
            source="test",
            category="code",
            aliases=[],
            messages=[dict(role="user", content=text or "Make " + key)],
            tools=[],
            thinking=False,
            convention="native",
            role="train",
            ancestry="verified",
            repository="test",
            revision="rev",
            source_revision="rev",
            source_sha256="pin",
            license="MIT",
            source_license="MIT",
        )
        | extra
    )
    r["prompt_sha256"] = a.protection.canonical_identity(
        {k: r[k] for k in ("messages", "tools", "thinking", "convention")}
    )
    return r


class Tests(unittest.TestCase):
    def test_markers(self):
        for marker in [
            "ＧＳＭ_８Ｋ",
            "MBPP",
            "databricks-dolly-15k",
            "held-out.２４",
            "suite-dev",
            "commitpack",
            "WildChat",
        ]:
            self.assertIn(
                "blocked_marker", a.Guard([], []).check(row(1, source_row={"aliases": [marker]}))[0]
            )
        for text, reason in [("abc@example.com", "sensitive"), ("<|eot|>", "control")]:
            self.assertIn(reason, a.Guard([], []).check(row(1, text))[0])

    def test_unrenderable(self):
        for text in ("＜image＞", "<VIDEO>"):
            self.assertIn("control", a.Guard([], []).check(row(1, text))[0])
        msg = dict(role="tool", content="result")
        self.assertIn("unrenderable_tool", a.Guard([], []).check(row(2, messages=[msg]))[0])

    def test_cross(self):
        g = a.Guard(["repository:org/app"], ["How many red birds flew 16 kilometres?"])
        self.assertIn(
            "protected_identity",
            g.check(row(0, aliases=["https://github.com/Org/App/issues/72"]))[0],
        )
        self.assertIn("template", g.check(row(1, "How many red birds flew 35 kilometres!"))[0])
        self.assertIn("topic", g.check(row(2, "Birds flew many kilometres through red clouds"))[0])
        g.check(row(3, aliases=["tree:root"]), True)
        self.assertIn("protected_identity", g.check(row(4, aliases=["ROOT"]))[0])
        self.assertIn("duplicate", g.check(row(4))[0])
        with self.assertRaises(ValueError):
            g.check(row(5) | {"prompt_sha256": "bad"})

    def test_history(self):
        text = " ".join("word" + chr(65 + i) for i in range(22))
        g = a.Guard([], [text])
        r = row(
            1,
            messages=[
                dict(role="assistant", content="before " + text.replace(" ", ", ") + " after"),
                dict(role="user", content="Continue"),
            ],
        )
        self.assertIn("word_span", g.check(r)[0])

    def test_draw(self):
        with tempfile.TemporaryDirectory(dir=a.HERE) as d:
            p = Path(d)
            spec = dict(
                production=dict(
                    stages=11,
                    stage_size=1000,
                    calibration_quotas={"code/*": 1},
                    thinking_per_stage=0,
                ),
                thinking={},
                quotas={"code/*": 1000},
                seed=777,
                sources=[
                    dict(
                        artifact=dict(sha256="pin"),
                        repository="test",
                        revision="rev",
                        license="MIT",
                    )
                ],
            )
            (p / "result.json").write_bytes(
                a.canonical_json(
                    dict(
                        train=11000,
                        calibration=1,
                        audit_100k_status="passed_provisional",
                        audit_500k_status="passed_provisional",
                    )
                )
            )
            (p / "protection.json").write_bytes(a.canonical_json(dict(identities=[row(2)["id"]])))
            (p / "calibration.jsonl").write_bytes(a.canonical_json(row(11001)))
            payload = b"".join(a.canonical_json(row(i)) for i in range(11000))
            for f in ("train.jsonl", "train-100k.jsonl"):
                (p / f).write_bytes(payload)
            for dest in ("x", "y"):
                report = a.run(
                    p,
                    p / dest,
                    a.Guard([row(0)["id"]], [row(1)["messages"][0]["content"]]),
                    {},
                    spec,
                )
                self.assertFalse(report["isolation_certified"])
                self.assertEqual(report["audit"]["train"]["rejected"], 3)
                self.assertEqual(report["quota_shortfalls"], {})
            for f in (p / "x").iterdir():
                self.assertEqual(f.read_bytes(), (p / "y" / f.name).read_bytes())

            def read(name):
                return [
                    json.loads(line)["id"]
                    for line in (p / "x" / (name + ".jsonl")).read_bytes().splitlines()
                ]

            full = read("screen")
            self.assertEqual(len(set(full)), 10000)
            self.assertTrue(set(full).isdisjoint(row(i)["id"] for i in (0, 1, 2, 11001)))
            self.assertEqual(read("draw_a"), full[:1000])
            self.assertEqual(read("draw_b"), full[1000:2000])
            self.assertEqual(read("subset_c"), full[:3000])


if __name__ == "__main__":
    unittest.main()
