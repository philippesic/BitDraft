import tempfile
import unittest
from pathlib import Path

import audit
import bridge
import test_bridge
from prompts import Official, too_long

import inputs
import store
from bitdraft.io import canonical_json, sha256_file


class FullReview(unittest.TestCase):
    def test_anonymous_10k(self):
        with tempfile.TemporaryDirectory(dir=inputs.HERE) as tmp:
            root = Path(tmp)
            draw = root / "draw"
            spec, digest = test_bridge.fixture(root, 1000)
            report, denied, raw = bridge.check_report(root, draw, digest, spec, {})
            guard, meta = audit.load()
            guard.ids.update(test_bridge.guard().ids)
            report.update(meta)
            (draw / "report.json").write_bytes(canonical_json(report))
            digest = sha256_file(draw / "report.json")
            admission = bridge.Admission(root, guard, report, denied, Official(), spec)
            before = [admission.admit(row)[0] for row in raw]
            slots = [i for i, row in enumerate(before) if too_long(row, spec)]
            pool = bridge.pool_index(root, report, denied, raw, 1000, True)
            after, changes, skips = bridge.fill(root, pool, admission, before, slots, 1000)
            out = root / "review"
            out.mkdir()
            bridge.publish(out, admission, before, after, changes, skips, 1000, report, digest)
            pins = dict(
                audit=digest,
                review=sha256_file(out / "review.json"),
                screen=sha256_file(out / "screen.jsonl"),
            )
            del admission, guard, pool
            data = inputs.review(out, draw, pins, 0, 10000)
            plan = store.capacity(data, "raw")
            print("production reader, synthetic 10k", plan, flush=True)
            self.assertEqual(len(data.items), 10000)
            self.assertEqual(plan["max_decisions"], 9006080)
            self.assertEqual(sum(bool(i.temperature) for i in data.items), 2517)
            self.assertEqual(sum(i.row["thinking"] for i in data.items), 2000)


if __name__ == "__main__":
    unittest.main()
