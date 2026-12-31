import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import audit
import bridge
from build_provisional_clean_bank import finalize_target_independent
from glimmer_writer.template import normalize_glimmer_messages
from glimmer_writer.writer import load_bank, prepare_glimmer_item
from prompts import HERE, MODEL, Official, encode, too_long
from test_audit import row

from bitdraft.data import bank, protection
from bitdraft.data.conventions import apply
from bitdraft.io import canonical_json, read_json, sha256_file


def spec(unit):
    original = read_json(audit.SPEC)
    return original | dict(
        production=original["production"]
        | dict(stages=11, stage_size=unit, calibration_quotas={"code/*": 1}, thinking_per_stage=0),
        quotas={"code/*": unit},
        thinking={},
        sources=[
            dict(artifact=dict(sha256="pin"), repository="test", revision="rev", license="MIT")
        ],
    )


def sample(r):
    seed = 13001
    return bank.bucket(["sampled", r["id"]], seed) < 250


def raw(index, text=None, **kw):
    r = row(index, text, **kw)
    messages = r["messages"]
    r.update(
        prompt_chars=sum(
            len(m["content"])
            + (len(json.dumps(m["tool_calls"], ensure_ascii=False)) if m.get("tool_calls") else 0)
            for m in messages
        )
        + (len(json.dumps(r["tools"], ensure_ascii=False)) if r["tools"] else 0),
        tokenization="target-independent-provisional",
        output_cap=2048 if r["thinking"] else 768,
    )
    if sample(r):
        r["sampling"] = dict(
            temperature=0.7,
            top_p=0.9,
            seed=bank.seeded_value(["sampling-seed", r["id"]], 13001) & 0x7FFFFFFF,
        )
    return json.loads(canonical_json(r))


def tool(convention="native"):
    tools = [
        dict(
            type="function",
            function=dict(
                name="measure",
                description="Check wavelength.",
                parameters=dict(type="object", properties=dict(unit=dict(type="string"))),
            ),
        )
    ]
    messages = [
        dict(role="user", content="Measure yellow"),
        dict(
            role="assistant",
            content="Checking",
            tool_calls=[
                dict(
                    id="call_a",
                    type="function",
                    function=dict(
                        name="measure", arguments='{"unit":"nm","settings":{"mode":"測定"}}'
                    ),
                )
            ],
        ),
        dict(role="tool", tool_call_id="call_a", content="584"),
    ]
    rendered, defs = apply(convention, messages, tools)
    names = protection.tool_families(tools)
    return raw(
        "tool",
        source="toucan",
        messages=rendered,
        tools=defs,
        aliases=names,
        split=names[0],
        convention=convention,
        **({"source_tools": tools} if not defs else {}),
    )


def guard():
    return audit.Guard(["unavailable-cal"], [])


def mixed(s):
    original = read_json(audit.SPEC)
    s["production"]["thinking_per_stage"] = 200
    s["production"]["calibration_quotas"] = original["production"]["calibration_quotas"]
    s.update(quotas=original["quotas"], thinking=original["thinking"])
    targets = bank._apportion_thinking(s["quotas"], s["thinking"], 200, s["seed"])
    train = []
    seen = set()
    for cell, n in s["quotas"].items():
        category = cell.split("/")[0]
        for thinking, count in [(True, targets[cell]), (False, n - targets[cell])]:
            base = len(train)
            indices = sorted(
                range(base, base + 11 * count),
                key=lambda i: audit.digest(audit.SEED + "|" + row(i)["id"]),
            )
            for pos, i in enumerate(indices):
                text = None
                if category == "code" and thinking and pos in (0, count, 2 * count, 7 * count):
                    text = ["zim ", "zap ", "xen ", "zen "][
                        (0, count, 2 * count, 7 * count).index(pos)
                    ] * 4000
                r = finalize_target_independent(
                    row(i, text, category=category, subtype="synthetic"),
                    s,
                    s["seed"],
                    set(),
                    set(),
                    seen,
                    Counter(),
                    force_thinking=thinking,
                    thinking_cap_default=2048,
                )
                if r is None:
                    raise ValueError("synthetic builder rejected input")
                train.append(r)
    train.sort(key=lambda r: r["id"])
    for i, r in enumerate(train):
        r.update(stage=i // 1000, order=i % 1000)
    return train


def fixture(p, unit=5, *, shortage=False, fallback=False, unchanged=False):
    s = spec(unit)
    if unit == 1000:
        train = mixed(s)
    else:
        train = [raw(i, stage=i // unit, order=i % unit) for i in range(11 * unit)]
        ranked = sorted(
            range(len(train)), key=lambda i: audit.digest(audit.SEED + "|" + train[i]["id"])
        )
        victim = ranked[0]

        def update(i, text, **kw):
            train[i] = raw(i, text, stage=i // unit, order=i % unit, **kw)

        if not unchanged:
            update(victim, "zim " * 4000)
        if unit >= 5:
            a, b, c, d = ranked[-unit : -unit + 4]
            train[a]["aliases"] = ["repository:twin/project"]
            train[ranked[3]]["aliases"] = ["repository:twin/project"]
            train[b]["aliases"] = ["blocked"]
            update(c, "lux " * 4000)
            if fallback:
                for i in ranked[-unit + 3 :]:
                    train[i]["category"] = "writing"
                train[ranked[4]]["aliases"] = ["repository:twin/project"]
            if shortage:
                for i in ranked[-unit + 3 :]:
                    update(i, "xyz " * 4000 + str(i))
            train[ranked[5]] = tool() | dict(stage=ranked[5] // unit, order=ranked[5] % unit)
    cal = raw("cal", aliases=["unavailable-cal"], order=0)
    reserved = [cal] + [
        raw(f"cal-{i}", order=i)
        for i in range(1, sum(s["production"]["calibration_quotas"].values()))
    ]
    names = {"heldout24", "blocked"}
    for entry in reserved:
        names.update(protection.source_names(entry) | {entry["prompt_sha256"]})
    (p / "calibration.jsonl").write_bytes(b"".join(canonical_json(entry) for entry in reserved))
    (p / "protection.json").write_bytes(
        canonical_json(
            dict(
                schema="provisional-bank-protection-v1",
                isolation_certified=False,
                identities=sorted(names),
            )
        )
    )
    (p / "result.json").write_bytes(
        canonical_json(
            dict(
                schema="provisional-bank-result-v1",
                isolation_certified=False,
                gsm8k_excluded_for_heldout24_safety=True,
                tokenization="target-independent-provisional",
                stages=11,
                stage_size=unit,
                train=len(train),
                calibration=len(reserved),
                audit_100k_status="passed_provisional",
                audit_500k_status="passed_provisional",
            )
        )
    )
    data = b"".join(canonical_json(r) for r in train)
    for name in ("train.jsonl", "train-100k.jsonl"):
        (p / name).write_bytes(data)
    audit.run(p, p / "draw", guard(), {}, s)
    return s, sha256_file(p / "draw/report.json")


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bridge.pins()
        cls.tok = Official()

    def test_pilot_and_hf_tools(self):
        from transformers import AutoTokenizer

        hf = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        for thinking, digest in [
            (False, "e78b08580e31513c384883022516e36e632b615a4815e3a14084c33ca87b1bd2"),
            (True, "7707730a97d0994588fa675ee9f31763313fae30b1eae574b8063c3fb9c0901b"),
        ]:
            r, _ = encode(
                raw(1, "Return just the number 42.", thinking=thinking), self.tok, spec(5)
            )
            self.assertEqual((r["input_tokens"], r["token_sha256"]), (148, digest))
        for x in [raw(1, "Café 😊"), tool(), tool("json"), tool("markdown"), raw(3, thinking=True)]:
            r, _ = encode(x, self.tok, spec(5))
            item = prepare_glimmer_item(r, self.tok, 0)
            expected = hf.apply_chat_template(
                normalize_glimmer_messages(x["messages"]),
                tools=x["tools"] or None,
                add_generation_prompt=True,
                reasoning_effort=item.reasoning_effort,
                cutoff_date="2026-02-28",
                current_date=None,
                return_dict=False,
            )
            self.assertEqual(list(item.prompt), expected)
            if x["tools"]:
                self.assertIn(200007, item.prompt)
                self.assertIn('<atem:invoke name="measure">', hf.decode(expected))
                self.assertIn('<tool_output name="measure">', hf.decode(expected))
            print(x["convention"], item.reasoning_effort, len(item.prompt), r["token_sha256"])

    def test_reserved_control(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            p = Path(tmp)
            s, _ = fixture(p, 5)
            cal = raw("unrenderable", "Describe <image> here", order=0)
            (p / "calibration.jsonl").write_bytes(canonical_json(cal))
            names = protection.source_names(cal) | {cal["prompt_sha256"], "heldout24"}
            (p / "protection.json").write_bytes(canonical_json(dict(
                schema="provisional-bank-protection-v1", isolation_certified=False, identities=sorted(names)
            )))
            admission = bridge.Admission(p, guard(), {"audit":{"cal":{"rows":1}}}, {"cal":{1}}, self.tok, s)
            self.assertIn("control", admission.cal[0]["flags"])
            self.assertIn(admission.cal[0]["token_sha256"], admission.protected)
            with self.assertRaises(ValueError):
                admission.admit(cal)

    def test_contract_refusals(self):
        s = spec(5)
        src = raw(1)
        r, _ = encode(src, self.tok, s)
        item = prepare_glimmer_item(r, self.tok, 0)
        for k, v in dict(
            token_sha256="0" * 64,
            template_sha256="0" * 64,
            input_tokens=10,
            reasoning_effort="high",
        ).items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                prepare_glimmer_item(r | {k: v}, self.tok, 0)
        with self.assertRaises(ValueError):
            self.tok.verify(r, [200000, *item.prompt[1:-1], 201818])
        t = tool()
        with self.assertRaisesRegex(ValueError, "tool bundle"):
            encode(t | dict(aliases=[]), self.tok, s)
        for bad in [
            src | dict(prompt_chars=42),
            src | dict(prompt_sha256="wrong"),
            src | dict(output_cap=1),
            src | dict(tokens=[1]),
            src | dict(role="dev"),
            src | dict(reasoning_effort="xhigh"),
            raw(2, "<|eot|>"),
            raw(2, "<image>"),
            raw(2, "＜｜start｜＞"),
            raw(
                3,
                messages=[
                    dict(role="system", content="Reasoning effort: 512."),
                    dict(role="user", content="hey"),
                ],
            ),
        ]:
            with self.assertRaises(ValueError):
                encode(bad, self.tok, s)
        self.assertFalse(too_long(dict(input_tokens=3328, output_cap=768), s))
        self.assertTrue(too_long(dict(input_tokens=3329, output_cap=768), s))

    def exercise(self, p, unit):
        s, digest = fixture(p, unit)
        result = bridge.build(p, p / "draw", p / "out", digest, s, guard(), {}, self.tok)
        print("review", result["draws"]["screen"], result["reserve_skips"])
        self.assertFalse(
            result["isolation_certified"]
            or result["generation_approved"]
            or result["calibration_released"]
        )
        self.assertEqual(result["calibration_flagged"], 1)
        self.assertEqual(len(result["changes"]), 4 if unit == 1000 else 1)
        if unit == 1000:
            for name, count in dict(draw_a=1, draw_b=1, subset_c=3, screen=4).items():
                summary = result["draws"][name]
                self.assertEqual(summary["replaced"], count)
                self.assertEqual(summary["after"]["thinking"], summary["after"]["rows"] // 5)
                for k in ("sampled", "categories", "thinking", "sources", "cap_sum"):
                    self.assertEqual(summary["before"][k], summary["after"][k])
        else:
            self.assertEqual(result["reserve_skips"], dict(related=1, overlength=1))
        slots = {c["slot"] for c in result["changes"]}
        original = list(bridge.lines(p / "draw/screen.jsonl"))
        rows, excluded = load_bank(p / "out/screen.jsonl", "train", 0, order="bank")
        cal = read_json(p / "out/calibration-reserve.json")
        self.assertEqual(len(cal["reserved"]), 64 if unit == 1000 else 1)
        for entry in cal["reserved"]:
            self.assertTrue({entry["id"], entry["token_sha256"]} <= excluded)
        self.assertIn("blocked", excluded)
        self.assertEqual(len(rows), 10 * unit)
        for i, (before, after, ids) in enumerate(
            zip(original, rows, bridge.lines(p / "out/prompt-ids.jsonl"), strict=True)
        ):
            self.assertEqual((after["stage"], after["order"]), divmod(i, unit))
            self.assertEqual(before["id"] != after["id"], i + 1 in slots)
            self.assertEqual(after["id"], ids["id"])
            self.assertEqual(after["token_sha256"], ids["token_sha256"])
            self.assertEqual(
                protection.canonical_identity({"tokens": ids["tokens"]}), ids["token_sha256"]
            )
        for name, (a, b) in bridge.DRAWS.items():
            self.assertEqual(
                list(bridge.lines(p / "out" / (name + ".jsonl"))), rows[a * unit : b * unit]
            )
        return s, digest

    def test_small(self):
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            p = Path(d)
            s, digest = self.exercise(p, 5)
            bridge.build(p, p / "draw", p / "replay", digest, s, guard(), {}, self.tok)
            bridge.compare(p / "out", p / "replay")
            with (p / "out/prompt-ids.jsonl").open("ab") as f:
                f.write(b" ")
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                bridge.compare(p / "out", p / "replay")

    def test_10k(self):
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            self.exercise(Path(d), 1000)

    def test_pinned_guard(self):
        g, meta = audit.load()
        self.assertEqual(len(meta["pins"]), 12)
        self.assertTrue(
            all(
                "protected_identity" in g.check(raw(i, aliases=[name]))[0]
                for i, name in enumerate(meta["coverage"]["removed_dev"])
            )
        )
        self.assertEqual(g.check(raw("clean", "Consider xzqube and jqzeta together."))[0], [])

    def test_fallback_and_unchanged(self):
        for fallback in (True, False):
            with tempfile.TemporaryDirectory(dir=HERE) as d:
                p = Path(d)
                s, digest = fixture(p, fallback=fallback, unchanged=not fallback)
                review = bridge.build(p, p / "draw", p / "out", digest, s, guard(), {}, self.tok)
                if fallback:
                    self.assertTrue(read_json(p / "draw/report.json")["audit"]["draw"]["related"])
                    self.assertEqual([c["slot"] for c in review["changes"]], [1, 50])
                    self.assertTrue(all(c["category_changed"] for c in review["changes"]))
                    self.assertEqual(
                        review["draws"]["screen"]["after"]["categories"], {"writing": 2, "code": 48}
                    )
                else:
                    self.assertEqual(review["changes"], [])
                    self.assertEqual(
                        [r["id"] for r in bridge.lines(p / "draw/screen.jsonl")],
                        [r["id"] for r in bridge.lines(p / "out/screen.jsonl")],
                    )

    def test_negative(self):
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            p = Path(d)
            s, digest = fixture(p)

            def build():
                bridge.build(p, p / "draw", p / "out", digest, s, guard(), {}, self.tok)

            for name in (
                "draw/draw_b.jsonl",
                "draw/report.json",
                "draw/quarantine.jsonl",
                "train.jsonl",
                "calibration.jsonl",
                "protection.json",
            ):
                path = p / name
                data = path.read_bytes()
                path.write_bytes(data + b" ")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    build()
                path.write_bytes(data)
                self.assertFalse((p / "out").exists())
            report, denied, rows = bridge.check_report(p, p / "draw", digest, s, {})
            state = bridge.Admission(p, guard(), report, denied, self.tok, s)
            state.protected.add(encode(rows[0], self.tok, s)[0]["token_sha256"])
            with self.assertRaisesRegex(ValueError, "protected token"):
                state.admit(rows[0])
            state.admit(rows[1] | dict(aliases=["repository:test/project"]))
            with self.assertRaisesRegex(ValueError, "related"):
                state.admit(rows[2] | dict(aliases=["https://github.com/Test/Project/issues/12"]))
            with self.assertRaisesRegex(ValueError, "protected token"):
                state.admit(raw("cal"))
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            p = Path(d)
            s, digest = fixture(p, shortage=True)
            with self.assertRaisesRegex(ValueError, "no eligible replacement"):
                build()
            self.assertFalse((p / "out").exists())


if __name__ == "__main__":
    unittest.main()
