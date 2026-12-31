import fcntl
import os
import resource
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

import archive
import test_store
import torch
from archive import LABELS, PACKED, RECEIPT, SEAL, SPEC, Archive, PackedCorpus
from reader import BANK, HERE, RECORD, LiveArchive, LiveCorpus
from sealed_input import SealedRun
from test_adapter import tiny_model, trainer_state
from test_store import FC, TINY, flip
from train_input import Policy, TrainingCorpus, int8_roundtrip
from trainer.dflash2_trainer import DFlash2TrainConfig

from bitdraft.io import canonical_json, read_json, sha256_file


def observe(fn):
    calls = Counter()
    functions = [
        LiveArchive.read,
        Archive.read,
        SealedRun.read,
        int8_roundtrip,
        archive.codec.encode_fused_int8_g128,
        archive.codec.decode_fused_int8_g128,
    ]
    names = {f.__code__: f.__qualname__ for f in functions}

    def profile(frame, event, arg):
        if event == "call" and (name := names.get(frame.f_code)):
            calls[name] += 1

    sys.setprofile(profile)
    try:
        fn()
    finally:
        sys.setprofile(None)
    return dict(calls)


def guarded(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0])
        if any(
            s in path
            for s in ("/synthetic/", "/archives/", "/packed-writer/banks/", "capture.safetensors")
        ):
            raise ValueError("unexpected control access")


def step(corpus):
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        cfg = DFlash2TrainConfig(Path(temp), updates=2, slots=16, head_rows=7, telemetry=False)
        trainer = corpus.trainer(tiny_model(), cfg)
        calls = observe(trainer.step)
        states = [trainer_state(trainer)]
        trainer.step()
        states.append(trainer_state(trainer))
        print(type(corpus).__name__, corpus.dataset_sha256, calls, states, "pieces", trainer.pieces)
        return states, calls, trainer.pieces


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live = LiveArchive()
        cls.old = Archive("mixed01")

    def test_anchors(self):
        for minimum in (15, 1):
            policy = Policy(min_labels=minimum, group_windows=2048, piece_limit=3)
            actual = LiveCorpus(self.live, policy)
            reference = TrainingCorpus(self.old.source, policy)
            self.assertEqual(actual.ends, reference.ends)
            counts = [
                test_store.StoreTests.compare(self, actual, reference, c)
                for c in reversed(range(len(reference)))
            ]
            anchors, labels = map(sum, zip(*counts, strict=True))
            self.assertEqual(anchors, sum(r.length - r.prompt - minimum for r in self.live.rows))
            print(dict(minimum=minimum, groups=len(actual), anchors=anchors, labels=labels))
        policy = Policy(group_windows=64, piece_limit=4)
        actual = LiveCorpus(self.live, policy)
        old = PackedCorpus(self.old, policy)
        self.assertEqual(actual.ends, old.ends)
        self.assertEqual(len(actual), 43)
        for c in (0, old.ends[2] + len(old), old.ends[3] - 1):
            print("packed comparison", c, test_store.StoreTests.compare(self, actual, old, c))

    def test_updates(self):
        actual = LiveCorpus(self.live, TINY, projection_sha256=FC)
        stored = PackedCorpus(self.old, TINY, projection_sha256=FC)
        dynamic = TrainingCorpus(self.old.source, TINY)
        self.assertEqual(len({c.dataset_sha256 for c in (actual, stored, dynamic)}), 3)
        states, calls, pieces = step(actual)
        self.assertEqual((pieces, states[-1]["labels"]), (4, 90))
        self.assertEqual(calls, {"LiveArchive.read": 1, "decode_fused_int8_g128": 33})
        for corpus in (stored, dynamic):
            other, dispatch, count = step(corpus)
            self.assertEqual((states, pieces), (other, count))
            self.assertNotIn("LiveArchive.read", dispatch)
            if corpus is dynamic:
                self.assertEqual(dispatch["encode_fused_int8_g128"], 33)
                self.assertEqual(dispatch["SealedRun.read"], 1)
        bf16 = TrainingCorpus(self.old.source, replace(TINY, storage="bf16"))
        original, dispatch, _ = step(bf16)
        self.assertEqual(dispatch, {"SealedRun.read": 1})
        self.assertNotEqual(original[0]["state_sha256"], states[0]["state_sha256"])

    def test_restrictions(self):
        corpus = LiveCorpus(self.live, TINY, projection_sha256=FC)
        for pin in (None, "0" * 64):
            changed = replace(corpus, projection_sha256=pin)
            self.assertNotEqual(changed.dataset_sha256, corpus.dataset_sha256)
            with self.assertRaisesRegex(ValueError, "projection"):
                changed.trainer(tiny_model(), None)
        with self.assertRaises(ValueError):
            replace(corpus, policy=replace(TINY, storage="bf16"))
        with self.assertRaises(ValueError):
            replace(corpus, run=self.old)
        for kwargs in (dict(stop=0), dict(stop=4097), dict(width=257)):
            with self.assertRaises(ValueError):
                self.live.read(1, **kwargs)

    def test_damage(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = shutil.copytree(BANK, Path(tmp) / "copy")
            row = root / "rows/00001"
            live = LiveArchive(root)
            for name in (
                SPEC,
                SEAL,
                "protection.json",
                "official-nvfp4.json",
                "live.json",
                "shards/streams-00000.json",
                "shards/streams-00000.receipt",
            ):
                with self.subTest(name=name):
                    flip(root / name, 0)
                    with self.assertRaises(ValueError):
                        LiveArchive(root)
                    flip(root / name, 0)
            for name, offset in (
                (RECORD, 1),
                (RECEIPT, 3),
                (LABELS, 100),
                (PACKED, 0),
                (PACKED, 32),
                (PACKED, 133152),
                (PACKED, (row / PACKED).stat().st_size - 1),
            ):
                with self.subTest(name=name, offset=offset):
                    flip(row / name, offset)
                    with self.assertRaises(ValueError):
                        live.read(1, stop=1)
                    flip(row / name, offset)
            with (row / "extra").open("w"):
                with self.assertRaises(ValueError):
                    live.read(1, stop=1)
            (row / "extra").unlink()
            fd = os.open(root, os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    LiveArchive(root)
            finally:
                os.close(fd)
            payload = row / PACKED
            moved = payload.rename(root.parent / "moved")
            payload.symlink_to(moved)
            with self.assertRaises(ValueError):
                live.read(1, stop=1)
            payload.unlink()
            moved.rename(payload)
            flip(payload, 140000)
            seal = read_json(root / SEAL)
            receipt = seal["rows"][1]
            receipt["files"][2]["sha256"] = sha256_file(payload)
            (row / RECEIPT).write_bytes(canonical_json(receipt))
            (root / SEAL).write_bytes(canonical_json(seal))
            with self.assertRaisesRegex(ValueError, "live seal"):
                LiveArchive(root)


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        "affinity",
        os.sched_getaffinity(0),
        "torch threads",
        torch.get_num_threads(),
        "cuda visible",
        os.environ["CUDA_VISIBLE_DEVICES"],
    )
    if sys.argv[1:] == ["standalone"]:
        sys.addaudithook(guarded)
        step(LiveCorpus(LiveArchive(), TINY, projection_sha256=FC))
    else:
        result = unittest.main(verbosity=2, exit=False).result
        print("peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        sys.exit(not result.wasSuccessful())
