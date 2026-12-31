import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import capture
import fixtures
import inputs
import store
import torch
from safetensors.torch import load_file, save_file

from bitdraft.io import canonical_json, file_ref, read_json, sha256_file

HERE = inputs.HERE
BUDGET = store.GIB


def fake_spec(data, features="fused"):
    files = json.loads((inputs.PILOT / "official6/official-nvfp4.json").read_bytes())
    return store.specification(
        data,
        dict(test="CPU only"),
        {inputs.MODEL.name: dict(files=files, sha256=inputs.TARGET)},
        features,
        "resident",
    )


class Fake:
    def __init__(self, data):
        self.data = data
        self.seen = []

    def generate(self, item, features, replay=None):
        self.seen.append(item.row["id"])
        answer = list(
            self.data.tokenizer.tokenize(
                " to=self<|message|>Think<|eom|><|start|>assistant to=user<|message|>42<|eot|>"
            )
        )
        if item.cap < len(answer):
            answer = answer[: item.cap]
        elif item.temperature:
            answer[-1] = 200001
        stats = capture.counts(item, answer, features)
        x = torch.full((stats["embedding_rows"], store.WIDTH[features]), 0.25, dtype=torch.bfloat16)
        return capture.Sample(
            answer,
            x,
            hashlib.sha256(capture.raw_bytes(x)).hexdigest(),
            "3" * 64,
            stats,
            capture.dispatch(item, stats),
        )


def crash(path):
    data = fixtures.example(path)
    original = os.rename

    def abrupt(src, dst):
        if Path(dst).name == "00001":
            os._exit(86)
        return original(src, dst)

    os.rename = abrupt
    store.run(path / "run", data, fake_spec(data), "generate", BUDGET, lambda _: Fake(data))


class WriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory(dir=HERE)
        cls.data = fixtures.example(Path(cls.cache.name))
        cls.spec = fake_spec(cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.cache.cleanup()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "run"
        self.engine = Fake(self.data)

    def execute(self, action="generate", **kw):
        return store.run(
            self.out, self.data, self.spec, action, BUDGET, lambda _: self.engine, **kw
        )

    def test_abrupt_resume(self):
        result = subprocess.run(
            [sys.executable, "-B", __file__, "crash", str(self.folder)], check=False
        )
        self.assertEqual(result.returncode, 86)
        self.assertTrue((self.out / "rows/.pending/capture.safetensors").is_file())
        first = self.out / "rows/00000/record.json"
        saved = first.stat()
        self.assertTrue(self.execute())
        self.assertEqual(saved.st_ino, first.stat().st_ino)
        self.assertEqual(self.engine.seen, [i.row["id"] for i in self.data.items[1:]])
        self.assertTrue(self.execute())
        self.assertTrue(self.execute("verify"))
        self.assertEqual(len(self.engine.seen), 3)
        self.assertTrue(self.execute("replay"))
        self.assertEqual(len(self.engine.seen), 7)
        other = self.folder / "fresh"
        store.run(other, self.data, self.spec, "generate", BUDGET, lambda _: Fake(self.data))
        self.assertEqual(
            (other / "complete.json").read_bytes(), (self.out / "complete.json").read_bytes()
        )

    def test_bounded_and_storage(self):
        with self.assertRaisesRegex(ValueError, "storage"):
            store.run(self.out, self.data, self.spec, "generate", 1, None)
        self.assertFalse(self.execute(max_new=2))
        self.assertFalse((self.out / "complete.json").exists())
        with self.assertRaisesRegex(ValueError, "missing committed"):
            self.execute("verify")
        with self.assertRaisesRegex(ValueError, "specification"):
            store.run(self.out, self.data, self.spec | dict(runtime={}), "generate", BUDGET, None)
        with store.locked(self.out, False), self.assertRaises(BlockingIOError):
            self.execute()
        self.assertTrue(self.execute(max_new=2))
        self.assertTrue(self.execute("verify"))
        self.assertEqual(len(self.engine.seen), 4)
        self.assertLess(
            sum(p.stat().st_size for p in self.out.rglob("*") if p.is_file()),
            store.capacity(self.data, "fused")["planned_bytes"],
        )

    def test_mask_and_stop(self):
        self.execute()
        a, b, c, d = [read_json(self.out / "rows" / f"{i:05d}" / "record.json") for i in range(4)]
        self.assertEqual([x["terminal_id"] for x in (a, b, c, d)], [200008, 200001, None, None])
        for i, row in enumerate([a, b, c, d]):
            stream = row["stream_row"]["stream"]
            p = stream["prompt_tokens"]
            x = load_file(self.out / "rows" / f"{i:05d}" / "capture.safetensors")
            self.assertEqual(x["tokens"].tolist(), stream["tokens"])
            self.assertEqual(x["tokens"][p:].tolist(), row["generated"][: len(x["tokens"]) - p])
            self.assertEqual(int(x["answer"].sum()), len(x["tokens"]) - p)
            self.assertTrue(torch.equal(x["next_answer"][:-1], x["answer"][1:]))
            self.assertFalse(x["next_answer"][-1])
            self.assertEqual(row["stop_position"], None if i > 1 else len(x["tokens"]))
            self.assertTrue(x["reasoning"].any())
            self.assertTrue(torch.equal(x["answer"], x["routing"] | x["user"] | x["reasoning"]))
            self.assertEqual(bool(x["user"].any()), i < 2)
            self.assertEqual(stream["origin"]["stop_type"], "eos" if i < 2 else "limit")
            self.assertEqual(stream["origin"]["seed"], self.data.items[i].seed)
            if i < 2:
                self.assertEqual([m["recipient"] for m in row["messages"]], ["self", "user"])
        self.assertEqual(len(c["generated"]), 9)

    def test_boundary_cases(self):
        it = self.data.items[0]
        tok = self.data.tokenizer
        for suffix, kinds in [
            (
                " to=commentary<|message|>Proceed<|eom|><|start|>assistant to=api.measure<|message|>{}",
                ["commentary", "tool"],
            ),
            (" to=", ["unknown"]),
            ("<|message|>bad", ["unknown"]),
            (" to=self<|message|>unfinished", ["reasoning"]),
            ("", []),
        ]:
            ids = list(it.prompt + tok.tokenize(suffix))
            msg, masks = capture.boundaries(it, ids, tok, False)
            self.assertEqual([m["kind"] for m in msg], kinds)
            self.assertEqual(int(masks["answer"].sum()), len(ids) - len(it.prompt))
        for token in (200000, 201818, 200018, 200091, 202048, -1, True, 200079):
            with self.assertRaises(ValueError):
                capture.valid_token(token)
        for answer in ([], [1], [200001, 2, 200008], [2] * 49):
            sample = self.engine.generate(it, "fused")
            sample.generated = answer
            sample.counts = capture.counts(it, answer, "fused") if answer else {}
            with self.assertRaises(ValueError):
                store.describe(it, tok, 0, self.spec, sample)

    def test_dispatch(self):
        self.execute()
        path = self.out / "rows/00000"
        meta = read_json(path / "record.json")
        for key in ("fast_pack", "tiled_head", "deferred", "restored"):
            changed = meta | dict(dispatch=meta["dispatch"] | {key: meta["dispatch"][key] + 1})
            (path / "record.json").write_bytes(canonical_json(changed))
            (path / "receipt.json").write_bytes(
                canonical_json(
                    [file_ref(path / name, path) for name in ("record.json", "capture.safetensors")]
                )
            )
            with self.assertRaisesRegex(ValueError, "dispatch"):
                self.execute("verify")

    def test_loader(self):
        from unittest.mock import patch

        with patch.object(inputs, "LOADER_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "accelerator"):
                inputs.runtime()

    def test_sampling(self):
        logits = torch.full((202048,), -20.0, dtype=torch.bfloat16)
        logits[[13, 18, 24, 45]] = 20
        greedy, sampled = self.data.items[:2]
        self.assertEqual(capture.choose(logits, greedy, None), 13)
        sampled = replace(sampled, top_p=0.45)

        def draw(seed):
            rng = random.Random(seed)
            return [capture.choose(logits, sampled, rng) for _ in range(10)]

        a = draw(sampled.seed)
        self.assertEqual(a, draw(sampled.seed))
        self.assertNotEqual(a, draw(sampled.seed + 1))
        self.assertEqual(set(a), {13, 18})
        logits[1] = float("nan")
        with self.assertRaises(ValueError):
            capture.choose(logits, greedy, None)

    def test_tampering(self):
        self.execute()
        path = self.out / "rows/00000"
        for file in (
            path / "record.json",
            path / "receipt.json",
            path / "capture.safetensors",
            self.out / "shards/streams-00000.json",
            self.out / "complete.json",
        ):
            original = file.read_bytes()
            file.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                self.execute()
            file.write_bytes(original)
        arrays = load_file(path / "capture.safetensors")
        arrays["next_answer"][0] = True
        save_file({k: v.clone() for k, v in arrays.items()}, path / "capture.safetensors")
        (path / "receipt.json").write_bytes(
            canonical_json(
                [file_ref(path / name, path) for name in ("record.json", "capture.safetensors")]
            )
        )
        with self.assertRaisesRegex(ValueError, "mask"):
            self.execute("verify")

    def test_input_checks(self):
        pins, spec = fixtures.fixture(self.folder)
        folder = self.folder / "review"

        def read(expected):
            return inputs.review(folder, self.folder, expected, 1, 2, fixture=spec)

        self.assertEqual(
            [i.prompt for i in read(pins).items], [i.prompt for i in self.data.items[1:3]]
        )
        for name in pins:
            with self.assertRaises(ValueError):
                read(pins | {name: "0" * 64})
        for name in (
            "prompt-ids.jsonl",
            "protection.json",
            "draw_a.jsonl",
            "calibration-reserve.json",
        ):
            path = folder / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "review drift"):
                read(pins)
            path.write_bytes(original)
        screen = folder / "screen.jsonl"
        rows = screen.read_bytes().splitlines(keepends=True)
        row = json.loads(rows[1])
        for change in (
            dict(aliases=["ｈｅｌｄ-out.２４"]),
            dict(aliases=["reserved-cal"]),
            dict(role="dev"),
            dict(output_cap=1),
            dict(sampling=dict(temperature=0.5, top_p=1, seed=2)),
        ):
            rows[1] = canonical_json(row | change)
            screen.write_bytes(b"".join(rows))
            report = read_json(folder / "review.json")
            report["files"]["screen.jsonl"] = file_ref(screen, folder)
            (folder / "review.json").write_bytes(canonical_json(report))
            with self.assertRaises(ValueError):
                read(
                    pins
                    | dict(review=sha256_file(folder / "review.json"), screen=sha256_file(screen))
                )


if __name__ == "__main__":
    if sys.argv[1:2] == ["crash"]:
        crash(Path(sys.argv[2]))
    else:
        unittest.main()
