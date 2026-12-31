from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path

import fixtures
import reviewed_input as reader
import store
import torch
from safetensors.torch import load_file, save_file

from bitdraft.data.protection import canonical_identity
from bitdraft.data.streams import shard_binding
from bitdraft.io import canonical_json, file_ref, read_json, sha256_bytes, sha256_file

SHORT = reader.WRITER / "synthetic/short02"
PINS = reader.Pins(
    audit="e3c8d9008fe3cdc2fc0f5277516bea98a8a8da9be90d5edfa43c1c6237b7825f",
    review="86d7acdb57b135b81dc951f84cd2ecc9d7576c2b22bcb24cad4d7df407be2b4a",
    screen="ee59d1f681ea1614f2503075f3707f7378c15319b5ef57fef9e600dcd670bc33",
    complete="0431d4739b501647fea3cba6602aaa0ca7bb52ca66ff3006ea20802179e8fb84",
    first=0,
    count=4,
)


def write(path, value):
    path.write_bytes(canonical_json(value))
    return sha256_file(path)


def receipt(folder):
    refs = [file_ref(folder / name, folder) for name in ("record.json", "capture.safetensors")]
    write(folder / "receipt.json", refs)
    return refs


def subset(root):
    spec = read_json(root / "specification.json")
    spec["inputs"].update(first=1, count=2)
    write(root / "specification.json", spec)
    run = canonical_identity(spec)
    rows = []
    for i in (0, 3):
        shutil.rmtree(root / "rows" / f"{i:05d}")
    for i in (1, 2):
        folder = root / "rows" / f"{i:05d}"
        path = folder / "record.json"
        write(path, read_json(path) | dict(run_sha256=run))
        rows.append(dict(index=i, files=receipt(folder)))
    part = root / "shards/streams-00000.json"
    shard = read_json(part)
    shard["records"] = shard["records"][1:3]
    ids = [r["id"] for r in shard["records"]]
    shard["provenance"] = {k: shard["provenance"][k] for k in ids}
    write(part, shard)
    write(
        part.with_suffix(".receipt"),
        dict(binding=shard_binding(spec, ids), shard=file_ref(part, part.parent)),
    )
    return write(
        root / "complete.json",
        dict(run_sha256=run, rows=rows, shards=[file_ref(part, root)], decisions=34, stored=33),
    )


class ReviewedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(dir=reader.HERE)
        cls.addClassCleanup(temp.cleanup)
        cls.fixture_root = Path(temp.name)
        pins, cls.fixture = fixtures.fixture(cls.fixture_root)
        if pins != PINS.upstream or sha256_file(SHORT / "complete.json") != PINS.complete:
            raise ValueError("fixed synthetic pins changed")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=reader.HERE)
        self.addCleanup(tmp.cleanup)
        self.audit = shutil.copytree(self.fixture_root, Path(tmp.name) / "audit")
        self.review = self.audit / "review"
        self.root = shutil.copytree(SHORT, Path(tmp.name) / "pilot")
        self.output = io.StringIO()
        self.enterContext(redirect_stdout(self.output))

    def rows(self, pins=PINS):
        return reader._checked(self.root, self.review, self.audit, pins, fixture=self.fixture)

    def rejected(self, reason, pins=PINS):
        with self.assertRaisesRegex(ValueError, reason):
            next(self.rows(pins))

    def bind(self, spec, pins=PINS):
        write(self.root / "specification.json", spec)
        path = self.root / "complete.json"
        sha = write(path, read_json(path) | dict(run_sha256=canonical_identity(spec)))
        return replace(pins, complete=sha)

    def test_full_pass_and_provenance(self):
        def inventory():
            return {
                p: (p.stat().st_mtime_ns, sha256_file(p))
                for tree in (self.root, self.audit)
                for p in tree.rglob("*")
                if p.is_file()
            }

        before = inventory()
        rows = list(self.rows())
        self.assertEqual(len(rows), 4)
        self.assertFalse(torch.cuda.is_initialized())
        self.assertLessEqual(len(os.sched_getaffinity(0)), 2)
        self.assertLessEqual(torch.get_num_threads(), 2)
        events = [json.loads(line.split(" ", 1)[1]) for line in self.output.getvalue().splitlines()]
        self.assertEqual([e["status"] for e in events[:-1]], ["verified"] * 4)
        self.assertEqual(events[-1]["complete_sha256"], PINS.complete)
        self.assertEqual(
            (events[-1]["decisions"], events[-1]["stored"], events[-1]["generated"]), (68, 66, 0)
        )
        self.assertEqual([len(r.anchors()) for r in rows], [23, 23, 8, 8])
        self.assertEqual([r.meta["prompt"] for r in rows], [148, 147, 146, 147])
        self.assertEqual([r.meta["temperature"] for r in rows], [0.0, 0.7, 0.7, 0.0])
        self.assertEqual([r.meta["stop"] for r in rows], ["eos", "eos", "limit", "limit"])
        self.assertEqual([r.meta["seed"] for r in rows], [0, 260121374, 1116070878, 0])
        for i, row in enumerate(rows):
            m = row.meta
            self.assertEqual(m["index"], i)
            self.assertIs(m["synthetic"], True)
            self.assertIs(m["isolation_certified"], False)
            self.assertIs(m["training_approved"], False)
            self.assertEqual(
                (m["target_precision"], m["features"], m["head"]), ("nvfp4", "raw", "resident")
            )
            self.assertTrue(m["upstream_gaps"])
            self.assertEqual(m["pins"], asdict(PINS))
            self.assertEqual(m["hf_outputs"], (1, 13, 25, 37, 49))
            self.assertEqual(row.raw.shape, (len(row.tokens), 33280))
            self.assertEqual(row.raw.dtype, torch.bfloat16)
            self.assertEqual(row.tokens.dtype, torch.int64)
            self.assertEqual(row.raw.device.type, "cpu")
            self.assertEqual(
                m["tokens_sha256"], canonical_identity({"tokens": row.tokens.tolist()})
            )
            self.assertEqual(
                m["prompt_sha256"],
                canonical_identity({"tokens": row.tokens[: m["prompt"]].tolist()}),
            )
            self.assertEqual(m["raw_sha256"], sha256_bytes(row.raw.view(torch.uint8).numpy()))
            src = load_file(SHORT / "rows" / f"{i:05d}" / "capture.safetensors")
            self.assertTrue(
                torch.equal(row.raw, src["raw"]) and torch.equal(row.tokens, src["tokens"])
            )
            self.assertEqual(row.anchors(1), range(m["prompt"], m["prompt"] + 1))
        rows[0].raw.zero_()
        rows[0].tokens.zero_()
        self.assertEqual(before, inventory())

    def test_nonzero_range(self):
        digest = subset(self.root)
        self.assertEqual(digest, "3c720bd3fecfd68a888d48df56f6a811e57ce23ae2b73cb0143738c755c4ef2b")
        rows = list(self.rows(replace(PINS, first=1, count=2, complete=digest)))
        self.assertEqual([r.meta["index"] for r in rows], [1, 2])
        self.assertEqual([r.meta["stored"] for r in rows], [24, 9])

    def test_external_pins_and_range(self):
        for key in ("audit", "review", "screen", "complete"):
            with self.subTest(key=key):
                self.rejected("complete digest|upstream pins", replace(PINS, **{key: "0" * 64}))
                for bad in ("", "3" * 63, "z" * 64, None):
                    with self.assertRaises(ValueError):
                        replace(PINS, **{key: bad})
        for first, count in ((True, 4), (0, False), (-1, 4), (0, 0), (9999, 2), (0, 1.5)):
            with self.assertRaises(ValueError):
                replace(PINS, first=first, count=count)
        for first, count in ((1, 4), (0, 3)):
            self.rejected("upstream pins or range", replace(PINS, first=first, count=count))

    def test_no_fixture_or_path_escape(self):
        for name in ("", "..", "../synthetic/short02", "/tmp", "a/b", ".hidden"):
            with self.assertRaises(ValueError):
                reader.iter_reviewed(name, "review", PINS)
            with self.assertRaises(ValueError):
                reader.iter_reviewed("pilot", name, PINS)
        with self.assertRaisesRegex(ValueError, "fixture mismatch"):
            next(reader._checked(self.root, self.review, self.audit, PINS))
        spec = read_json(self.root / "specification.json")
        spec["inputs"]["fixture"] = False
        self.rejected("fixture mismatch", self.bind(spec))
        del spec["runtime"]["fixture"]
        self.rejected("fixture mismatch", self.bind(spec))

    def test_rebound_specification(self):
        original = read_json(self.root / "specification.json")
        for field, change, reason in (
            ("settings", {"features": "fused"}, "raw settings"),
            ("settings", {"head": "streamed"}, "raw settings"),
            ("settings", {"hf_outputs": [49, 37, 25, 13, 1]}, "raw settings"),
            ("runtime", {"versions": {}}, "runtime mismatch"),
            ("inputs", {"gaps": []}, "unbound writer"),
            (
                "packages",
                {reader.inputs.ASSISTANT.name: dict(files=[], sha256="0" * 64)},
                "package digest",
            ),
        ):
            with self.subTest(change=change):
                self.rejected(reason, self.bind(original | {field: original[field] | change}))
        self.rejected("raw settings", self.bind(original | dict(isolation_certified=True)))

    def test_upstream_drift(self):
        for path in (
            self.audit / "report.json",
            self.review / "review.json",
            self.review / "screen.jsonl",
            self.review / "protection.json",
            self.review / "prompt-ids.jsonl",
            self.review / "calibration-reserve.json",
        ):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                self.rejected("pin|review drift")
                path.write_bytes(original)

    def test_rebound_review(self):
        path = self.review / "review.json"
        meta = read_json(path)
        spec = read_json(self.root / "specification.json")
        for flag in (
            "training_approved",
            "isolation_certified",
            "generation_approved",
            "calibration_released",
        ):
            digest = write(path, meta | {flag: True})
            spec["inputs"]["review"] = digest
            self.rejected("approval|provenance", self.bind(spec, replace(PINS, review=digest)))

    def test_layout_and_lock(self):
        with store.locked(self.root, False), self.assertRaises(BlockingIOError):
            next(self.rows())
        for name in (
            "complete.json",
            "rows",
            "rows/00000",
            "rows/00000/capture.safetensors",
            "shards/streams-00000.receipt",
        ):
            path = self.root / name
            saved = self.root.parent / "original"
            path.rename(saved)
            path.symlink_to(saved)
            self.rejected("linked|redirected")
            path.unlink()
            saved.rename(path)
        (self.root / "rows/.pending").mkdir()
        self.rejected("inventory")

    def test_corrupt_last_row_or_shard_blocks_first(self):
        for name in (
            "protection.json",
            "official-nvfp4.json",
            "shards/streams-00000.json",
            "shards/streams-00000.receipt",
            "rows/00003/receipt.json",
            "rows/00003/record.json",
            "rows/00003/capture.safetensors",
        ):
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                self.rejected("missing or changed")
                path.write_bytes(original)

    def test_recomputed_receipts_fail_on_dispatch_mask_and_tap(self):
        folder = self.root / "rows/00000"
        meta = folder / "record.json"
        original = meta.read_bytes()
        changed = read_json(meta)
        changed["dispatch"]["fast_pack"] = 0
        write(meta, changed)
        receipt(folder)
        self.rejected("dispatch witness")
        meta.write_bytes(original)
        path = folder / "capture.safetensors"
        for key, reason in (
            ("answer", "mask or stream"),
            ("tokens", "mask or stream"),
            ("raw", "tap digest"),
        ):
            with self.subTest(key=key):
                tensors = load_file(SHORT / "rows/00000/capture.safetensors")
                tensors[key] = tensors[key].clone()
                tensors[key].view(-1)[0] = 1
                save_file(tensors, path)
                receipt(folder)
                self.rejected(reason)

    def test_read_time_rebinding(self):
        with closing(self.rows()) as rows:
            self.assertEqual(next(rows).meta["index"], 0)
            folder = self.root / "rows/00001"
            path = folder / "record.json"
            write(path, read_json(path) | dict(logits_sha256="1" * 64))
            receipt(folder)
            with self.assertRaisesRegex(ValueError, "row changed since verification"):
                next(rows)
        with store.locked(self.root, False):
            self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
