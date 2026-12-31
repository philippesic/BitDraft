import copy
import json
import unittest

import torch
from check import check_trace
from inputs_screen import ACCEPT, examples, policy
from provenance import FUSED, RAW
from scoring import paired, reference_check, score
from screen import roundtrip
from sealed_input import SYNTH1

from assets import reviewed


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = examples()
        cls.known = json.loads(ACCEPT.read_text())

    def test_seals_and_schedule(self):
        self.assertFalse(torch.cuda.is_available())
        self.assertEqual([len(e.anchors) for e in self.rows], [23, 23, 8, 8])
        for i, ex in enumerate(self.rows):
            self.assertEqual(
                ex.meta["mode"], "greedy_prefix" if i in (0, 3) else "sampled_label_agreement"
            )
            (row,) = examples(SYNTH1 / "raw", RAW, i, 3)
            self.assertEqual(list(row.anchors), list(ex.anchors[:3]))
            self.assertTrue(torch.equal(row.raw, ex.raw))
            self.assertIsNone(row.sealed)
        self.assertEqual(self.rows[0].meta["tokens_sha256"], self.known["tokens_sha256"])

    def test_reject_wrong_inputs(self):
        for folder, pin, index, limit in [
            ("raw", FUSED, 0, 3),
            ("fused", FUSED, 0, 3),
            ("raw", RAW, 4, 3),
            ("raw", RAW, None, 3),
            ("raw", RAW, 1, 0),
            ("raw", RAW, 1, 33),
        ]:
            with self.assertRaises(ValueError):
                examples(SYNTH1 / folder, pin, index, limit)
        row, data, _, _ = reviewed(SYNTH1 / "raw", RAW, 1)
        bad = copy.deepcopy(row)
        bad["stream"]["origin"]["temperature"] = 0
        with self.assertRaises(ValueError):
            policy(bad, data)
        row["stream"]["supervised_spans"][0][0] += 1
        with self.assertRaises(ValueError):
            policy(row, data)

    def test_codec(self):
        x = self.rows[0]
        _, info = roundtrip(x.sealed)
        self.assertEqual(info["sha256"], self.known["storage"]["codec_sha256"])
        self.assertEqual(info["decoded_rel_l2"], self.known["storage"]["before_norm"]["int8"])
        y, info = roundtrip(x.raw)
        self.assertEqual(y.shape, x.raw.shape)
        self.assertGreater(info["bf16_rel_l2"], 0)
        self.assertTrue(torch.equal(y[: x.anchors[0]], roundtrip(x.raw[: x.anchors[0]])[0]))

    def test_independent_recount(self):
        for ex in self.rows:
            base, changed = [], []
            for a in ex.anchors:
                gold = ex.tokens[a + 1 : a + 16].tolist()
                candidates = [[t, *[t + i for i in range(1, 16)]] for t in gold]
                proposed = [t + (i == a % 4) for i, t in enumerate(gold)]
                base.append(
                    dict(anchor=a, gold=gold, candidates=candidates, proposals=gold, unary=gold)
                )
                changed.append(dict(base[-1], proposals=proposed))
            report = score(changed, base, ex.meta["stored"])
            check_trace(ex, changed, base, report)
            report["surviving"][0] += 1
            with self.assertRaises(AssertionError):
                check_trace(ex, changed, base, report)
            report = score(base, changed, ex.meta["stored"])
            check_trace(ex, base, changed, report)
            self.assertGreater(report["longer_prefixes"], 0)
            self.assertEqual(report["full_anchors"], 9 if ex.meta["stored"] == 24 else 0)

    def test_scoring_and_trace(self):
        k = self.known
        st = k["storage"]
        names = ("bf16", "int8")
        traces = {
            name: [{a: b for a, b in r.items() if a != "target_scaled"} for r in k["traces"][name]]
            for name in names
        }
        scores = {name: score(t, traces["bf16"], 24) for name, t in traces.items()}
        drift = {
            name: dict(
                before_cast=st["before_norm"][name],
                after_norm=st["after_norm"][name],
                changed_inputs=st["changed_inputs"][name],
            )
            for name in names
        }
        example = dict(
            meta=self.rows[0].meta,
            traces=traces,
            scores=scores,
            drift=drift,
            codec={"int8": {"sha256": st["codec_sha256"]}},
        )
        reference_check(example, k)
        self.assertEqual(scores["int8"]["distinct_first_differences"], [160])
        self.assertEqual(scores["int8"]["shorter_prefixes"], 2)
        traces["int8"][0]["anchor"] += 1
        with self.assertRaises(ValueError):
            reference_check(example, k)
        with self.assertRaises(ValueError):
            paired(traces["int8"], traces["bf16"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
