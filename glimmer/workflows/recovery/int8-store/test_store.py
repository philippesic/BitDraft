from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from archive import (
    HERE,
    LABELS,
    PACKED,
    PINS,
    RECEIPT,
    SEAL,
    SOURCES,
    SPEC,
    WIDTH,
    Archive,
    PackedCorpus,
    build,
    source,
)
from glimmer_writer import codec
from sealed_input import MASKS, SealedRun
from test_adapter import tiny_model, trainer_state
from train_input import FusionBinding, Policy, TrainingCorpus, int8_roundtrip
from trainer.dflash2_trainer import DFlash2TrainConfig

from bitdraft.io import canonical_json, read_json, sha256_file

FC = "7c0ce45a16a2c0f2291b2f1e2fc988462382b0d72ba623d922289cfae621dbe3"
TINY = Policy(min_labels=1, group_windows=3, piece_limit=2, fixture_width=32)


def resumed(checkpoint):
    cfg = DFlash2TrainConfig(
        checkpoint.parent.parent, updates=2, slots=16, head_rows=7, telemetry=False
    )
    corpus = PackedCorpus(Archive("short02"), TINY, projection_sha256=FC)
    trainer = corpus.trainer(tiny_model(), cfg)
    trainer.restore(checkpoint)
    trainer.step()
    return trainer_state(trainer)


def observed_sample(corpus):
    functions = (
        SealedRun.read,
        Archive.read,
        int8_roundtrip,
        codec.encode_fused_int8_g128,
        codec.decode_fused_int8_g128,
    )
    calls = {f.__qualname__: 0 for f in functions}
    names = {f.__code__: f.__qualname__ for f in functions}

    def profile(frame, event, arg):
        if event == "call" and (name := names.get(frame.f_code)):
            calls[name] += 1

    sys.setprofile(profile)
    try:
        corpus.sample(0)
    finally:
        sys.setprofile(None)
    return calls


def flip(path, offset):
    with path.open("r+b") as f:
        f.seek(offset)
        value = f.read(1)[0]
        f.seek(offset)
        f.write(bytes([value ^ 1]))


class StoreTests(unittest.TestCase):
    def test_all_values(self):
        positions = 0
        for name in SOURCES:
            archive = Archive(name)
            for i, row in enumerate(archive.rows):
                expected_id, raw = archive.source.read(i)
                actual_id, packed = archive.read(i)
                self.assertEqual(expected_id, actual_id)
                self.assertEqual(set(packed), set(raw))
                for key in (*MASKS, "tokens"):
                    self.assertEqual(raw[key].dtype, packed[key].dtype)
                    self.assertTrue(torch.equal(raw[key], packed[key]))
                self.assertEqual(packed["raw"].dtype, torch.bfloat16)
                for start in range(0, row.length, 64):
                    expected = int8_roundtrip(raw["raw"][start : start + 64])
                    actual = packed["raw"][start : start + 64]
                    self.assertTrue(
                        torch.equal(expected.view(torch.int16), actual.view(torch.int16))
                    )
                positions += row.length
                del raw, packed, actual, expected
        self.assertEqual(positions, 11264)
        print(dict(positions=positions, exact_bf16_bits=positions * WIDTH, masks=len(MASKS)))

    def compare(self, packed, ref, cursor):
        cap, windows, piece = packed.sample(cursor)
        original, batch, limit = ref.sample(cursor)
        self.assertEqual((windows, piece), (batch, limit))
        for key in vars(original):
            if key != "features":
                self.assertEqual(getattr(original, key), getattr(cap, key))
        self.assertEqual(cap.features.dtype, original.features.dtype)
        self.assertTrue(
            torch.equal(original.features.view(torch.int16), cap.features.view(torch.int16))
        )
        self.assertEqual(torch.count_nonzero(cap.features[windows[-1].anchor :]).item(), 0)
        for w in windows:
            self.assertEqual(w.labels, cap.tokens[w.anchor + 1 : w.anchor + 16])
        return len(windows), sum(len(w.labels) for w in windows)

    def test_all_anchors(self):
        for minimum in (15, 1):
            policy = Policy(group_windows=2048, min_labels=minimum, piece_limit=3)
            anchors = labels = 0
            for name in SOURCES:
                store = Archive(name)
                packed = PackedCorpus(store, policy)
                ref = TrainingCorpus(store.source, policy)
                self.assertEqual(packed.ends, ref.ends)
                for cursor in reversed(range(len(ref))):
                    count, terms = self.compare(packed, ref, cursor)
                    anchors += count
                    labels += terms
            print(dict(minimum=minimum, anchors=anchors, labels=labels))
            self.assertEqual(
                anchors,
                sum(max(0, r.length - r.prompt - minimum) for n in SOURCES for r in source(n).rows),
            )

    def test_early_groups_wrap_and_tail(self):
        store = Archive("mixed01")
        policy = Policy(min_labels=1, group_windows=64, piece_limit=7)
        packed = PackedCorpus(store, policy)
        ref = TrainingCorpus(store.source, policy)
        first = ref.ends[2]
        self.assertEqual(self.compare(packed, ref, first + len(ref)), (64, 960))
        self.assertEqual(self.compare(packed, ref, ref.ends[3] - 1), (63, 840))
        short = Archive("short02")
        for cursor in (0, 1, 7, 21, 22):
            self.compare(PackedCorpus(short, TINY), TrainingCorpus(short.source, TINY), cursor)

    def test_dispatch(self):
        store = Archive("short02")
        reference = observed_sample(TrainingCorpus(store.source))
        packed = observed_sample(PackedCorpus(store))
        print(dict(reference=reference, archive=packed))
        self.assertEqual(list(reference.values()), [1, 0, 1, 3, 3])
        self.assertEqual(list(packed.values()), [0, 1, 0, 0, 3])

    def test_trainer(self):
        store = Archive("short02")
        packed = PackedCorpus(store, TINY, projection_sha256=FC)
        ref = TrainingCorpus(store.source, TINY)
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            cfg = DFlash2TrainConfig(Path(temp), updates=2, slots=16, head_rows=7, telemetry=False)
            baseline = ref.trainer(tiny_model(), cfg)
            trainer = packed.trainer(tiny_model(), cfg)
            for step in (1, 2):
                self.assertEqual(baseline.step(), trainer.step())
                self.assertEqual(trainer_state(baseline), trainer_state(trainer))
                if step == 1:
                    checkpoint = trainer.save_checkpoint()
            self.assertEqual((trainer.pieces, trainer.clocks.dataset_labels), (4, 90))
            child = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "from test_store import *; print(json.dumps(resumed(Path(sys.argv[1]))))",
                    str(checkpoint),
                ],
                timeout=60,
            )
            self.assertEqual(json.loads(child), trainer_state(trainer))
            print(dict(resume_exact=True, **trainer_state(trainer)))
            model = tiny_model()
            with torch.no_grad():
                model.fusion.operand[0, 0] += 1.0
            with self.assertRaisesRegex(ValueError, "projection"):
                packed.trainer(model, cfg)
            with self.assertRaisesRegex(ValueError, "projection"):
                PackedCorpus(store, TINY).trainer(tiny_model(), cfg)
            for changed in (
                replace(packed, policy=replace(TINY, min_labels=3)),
                replace(packed, run=Archive("mixed01")),
                ref,
            ):
                with self.assertRaisesRegex(ValueError, "dataset mismatch"):
                    changed.trainer(tiny_model(), cfg).restore(checkpoint)
            self.assertNotEqual(
                replace(packed, projection_sha256="0" * 64).dataset_sha256, packed.dataset_sha256
            )

    def test_restart(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            base = Path(tmp)
            self.assertIsNone(build("short02", base=base, max_new=2))
            root = base / "short02"
            payload = root / "00000" / PACKED
            before = payload.stat()
            with self.assertRaises(ValueError):
                Archive("short02", base=base)
            pending = root / ".pending-test"
            pending.mkdir()
            (pending / "partial").write_bytes(b"partial")
            self.assertEqual(build("short02", base=base), PINS["short02"])
            self.assertEqual(build("short02", base=base), PINS["short02"])
            self.assertEqual(
                (before.st_ino, before.st_mtime_ns),
                (payload.stat().st_ino, payload.stat().st_mtime_ns),
            )
            Archive("short02", base=base).verify_all()
            self.assertEqual((pending / "partial").read_bytes(), b"partial")
            fd = os.open(root, os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    Archive("short02", base=base)
                with self.assertRaises(BlockingIOError):
                    build("short02", base=base)
            finally:
                os.close(fd)

    def test_drift(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            base = Path(tmp)
            root = base / "short02"
            shutil.copytree(Archive("short02").root, root)
            packed = Archive("short02", base=base)
            folder = root / "00000"
            for name, offset in (
                (PACKED, 0),
                (PACKED, 40),
                (PACKED, WIDTH * 4 + 36),
                (PACKED, (folder / PACKED).stat().st_size - 1),
                (LABELS, 30),
                (RECEIPT, 10),
            ):
                path = folder / name
                flip(path, offset)
                with self.assertRaises(ValueError):
                    packed.read(0, stop=1)
                flip(path, offset)
            for path in (root / SEAL, root / SPEC):
                flip(path, 20)
                with self.assertRaises(ValueError):
                    Archive("short02", base=base)
                flip(path, 20)
            payload = folder / PACKED
            old = payload.rename(base / "original")
            payload.symlink_to(old)
            with self.assertRaises(ValueError):
                packed.read(0)
            payload.unlink()
            old.rename(payload)
            flip(payload, 144)
            receipt = read_json(folder / RECEIPT)
            receipt["files"][0]["sha256"] = sha256_file(payload)
            (folder / RECEIPT).write_bytes(canonical_json(receipt))
            seal = read_json(root / SEAL)
            seal["rows"][0] = receipt
            (root / SEAL).write_bytes(canonical_json(seal))
            with self.assertRaisesRegex(ValueError, "archive seal"):
                Archive("short02", base=base)
            with self.assertRaisesRegex(ValueError, "untrusted archive"):
                build("short02", base=base)

    def test_guards(self):
        for name in ("provisional", "../short02", "short02-fused"):
            with self.assertRaises(ValueError):
                Archive(name)
        store = Archive("short02")
        with self.assertRaises(ValueError):
            PackedCorpus(store, Policy(storage="bf16"))
        with self.assertRaises(ValueError):
            PackedCorpus(store, binding=FusionBinding("0" * 64, "0" * 64, "0" * 64))
        with self.assertRaises(ValueError):
            PackedCorpus(store).sample(-1)
        with self.assertRaises(ValueError):
            store.read(0, stop=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
