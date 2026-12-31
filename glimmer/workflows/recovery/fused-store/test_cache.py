from __future__ import annotations

import fcntl
import os
import resource
import shutil
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import gguf
import torch
from fused_store import (
    BINDING,
    FACTORS,
    FC,
    HERE,
    LABELS,
    PACKED,
    PIN,
    RECEIPT,
    ROOT,
    SEAL,
    SHAPE,
    SPEC,
    Archive,
    D,
    FusedCorpus,
    build,
    sources,
    specification,
)
from fusion_binding import load_fc_weight, open_synth1
from glimmer_writer import codec
from provenance import BF, checked
from safetensors.torch import save
from sealed_input import MASKS, SealedRun, require
from test import VOCAB, CountFC
from train_input import MASK, Policy, TrainingCorpus, int8_roundtrip
from trainer.dflash2_model import DFlash2Control, DFlash2Geometry, dflash2_shapes
from trainer.dflash2_trainer import DFlash2TrainConfig, DFlash2Trainer

from bitdraft.io import canonical_json, read_json, sha256_bytes, sha256_file
from bitdraft.model.gguf_io import open_gguf
from bitdraft.model.weights import fusion_identity

COMPACT = HERE.parent / "compact/w1a8-Q4_K.gguf"
COMPACT_FILE = "5f6cae81ef23e5de3b08ca03c2b7c8cbeac4f9bf3c94cbeda3951638a80599d7"
COMPACT_FC = "6374cb13b0bcd6db81b5f4060df0e2d392d22f4d7de5136f864b03246829fff4"
TAILS = Policy(min_labels=1)
PIECES = Policy(min_labels=1, group_windows=3, piece_limit=2)


def trace(fn):
    calls = {
        f.__code__: 0
        for f in (
            SealedRun.read,
            Archive.read,
            codec.encode_fused_int8_g128,
            codec.decode_fused_int8_g128,
        )
    }

    def profile(frame, event, arg):
        if event == "call" and frame.f_code in calls:
            calls[frame.f_code] += 1

    sys.setprofile(profile)
    try:
        fn()
    finally:
        sys.setprofile(None)
    return tuple(calls.values())


def fresh_root(test):
    tmp = tempfile.TemporaryDirectory(dir=HERE)
    test.addCleanup(tmp.cleanup)
    return Path(tmp.name)


def flip(path, offset):
    with path.open("r+b") as f:
        f.seek(offset)
        byte = f.read(1)[0]
        f.seek(offset)
        f.write(bytes([byte ^ 1]))


def equal_bits(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


class Cache(unittest.TestCase):
    def test_exact_payloads(self):
        raw, fused = sources(verify=True)
        archive = Archive()
        rows = []
        positions = changed = 0
        for i, row in enumerate(fused.rows):
            name, source = fused.read(i)
            actual, stored = archive.read(i)
            self.assertEqual(actual, name)
            y = source.pop("fused")
            z = stored.pop("fused")
            self.assertEqual(set(stored), {*MASKS, "tokens"})
            for key in stored:
                self.assertTrue(equal_bits(stored[key], source[key]))
            self.assertTrue(equal_bits(z, int8_roundtrip(y)))
            changed += (y.view(torch.int16) != z.view(torch.int16)).sum().item()
            positions += row.length
            payload = codec.encode_fused_int8_g128(y.float().numpy(), FACTORS)
            labels = save(source)
            refs = [
                dict(path=key, bytes=len(value), sha256=sha256_bytes(value))
                for key, value in [(PACKED, payload), (LABELS, labels)]
            ]
            rows.append(dict(source=asdict(row), files=refs))
            self.assertEqual((ROOT / f"{i:05d}" / PACKED).read_bytes(), payload)
        reference = canonical_json(
            dict(specification_sha256=sha256_bytes(specification(raw, fused)), rows=rows)
        )
        self.assertEqual(sha256_bytes(reference), PIN)
        self.assertEqual(reference, (ROOT / SEAL).read_bytes())
        self.assertEqual(positions, 654)
        self.assertGreater(changed, 0)
        total = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        packed = sum(p.stat().st_size for p in ROOT.rglob(PACKED))
        print(
            dict(
                positions=positions,
                exact_bf16_bits=positions * D,
                masks=len(MASKS),
                changed_vs_bf16=changed,
            )
        )
        print(
            dict(
                total=total,
                packed=packed,
                labels=sum(p.stat().st_size for p in ROOT.rglob(LABELS)),
                fused_bf16_capture=sum(r.size for r in fused.rows),
                raw_bf16_capture=sum(r.size for r in raw.rows),
            )
        )
        print(
            "10k x 2048 feature bytes fused/raw",
            *[10000 * codec.encoded_byte_size(2048, w) for w in (D, D * 5)],
        )

    def test_groups(self):
        a = Archive()
        for policy, totals in [
            (Policy(), (2, 18, 270)),
            (TAILS, (4, 62, 552)),
            (PIECES, (22, 62, 552)),
        ]:
            packed = FusedCorpus(a, policy)
            ref = TrainingCorpus(a.source, policy, BINDING)
            self.assertEqual(packed.ends, ref.ends)
            self.assertNotEqual(packed.dataset_sha256, ref.dataset_sha256)
            count = labels = 0
            for cursor in reversed(range(len(packed), 2 * len(packed))):
                cap, w, p = packed.sample(cursor)
                expected, windows, limit = ref.sample(cursor)
                self.assertEqual((w, p), (windows, limit))
                for key in vars(expected):
                    if key != "features":
                        self.assertEqual(getattr(cap, key), getattr(expected, key))
                self.assertTrue(equal_bits(cap.features, expected.features))
                self.assertEqual(
                    cap.features[w[-1].anchor :].view(torch.int16).count_nonzero().item(), 0
                )
                count += len(w)
                labels += sum(len(x.labels) for x in w)
            self.assertEqual((len(packed), count, labels), totals)
            print(
                "min/group, groups/windows/labels", policy.min_labels, policy.group_windows, totals
            )
        calls = trace(lambda: packed.sample(0))
        control = trace(lambda: ref.sample(0))
        self.assertEqual(calls, (0, 1, 0, 3))
        self.assertEqual(control, (1, 0, 3, 3))
        self.assertEqual(trace(lambda: a.read(0, stop=1)), (0, 1, 0, 1))
        print("source/packed/encode/decode, cache and control", calls, control)

    def test_admission(self):
        a = Archive()
        for wrong in (
            None,
            replace(BINDING, fusion_sha256=COMPACT_FC),
            replace(BINDING, complete_sha256=PIN),
        ):
            with self.assertRaisesRegex(ValueError, "fixed replay binding"):
                FusedCorpus(a, binding=wrong)
        for policy in (Policy(storage="bf16"), Policy(fixture_width=32)):
            with self.assertRaises(ValueError):
                FusedCorpus(a, policy)
        with self.assertRaises(ValueError):
            FusedCorpus(a.source)
        for stop in (0, 173, False):
            with self.assertRaises(ValueError):
                a.read(0, stop=stop)

    def test_resume(self):
        root = fresh_root(self)
        self.assertIsNone(build(root, max_new=1))
        first = (root / "00000" / PACKED).stat()
        with self.assertRaises(ValueError):
            Archive(root)
        self.assertEqual(build(root), PIN)
        self.assertEqual(first.st_ino, (root / "00000" / PACKED).stat().st_ino)
        self.assertEqual(first.st_mtime_ns, (root / "00000" / PACKED).stat().st_mtime_ns)
        Archive(root).read(3)
        (root / "00003" / PACKED).unlink()
        with self.assertRaises(ValueError):
            build(root)

    def test_corruption(self):
        root = shutil.copytree(ROOT, fresh_root(self), dirs_exist_ok=True)
        a = Archive(root)
        folder = root / "00000"
        packed = folder / PACKED
        for path, offset in [
            (packed, 0),
            (packed, 32),
            (packed, 32 + D * 4),
            (packed, 32 + D * 4 + 172 * 104),
            (packed, packed.stat().st_size - 1),
            (folder / LABELS, 17),
            (folder / RECEIPT, 1),
        ]:
            flip(path, offset)
            with self.assertRaises(ValueError):
                a.read(0, stop=1)
            flip(path, offset)
        for path in (root / SPEC, root / SEAL, folder / RECEIPT):
            flip(path, 1)
            with self.assertRaises(ValueError):
                Archive(root)
            flip(path, 1)
        fd = os.open(root, os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                a.read(0)
        finally:
            os.close(fd)
        old = packed.read_bytes()
        packed.unlink()
        packed.symlink_to(ROOT / "00000" / PACKED)
        with self.assertRaises(ValueError):
            a.read(0)
        packed.unlink()
        packed.write_bytes(old[:-1])
        with self.assertRaises(ValueError):
            a.read(0, stop=1)
        packed.write_bytes(old)
        flip(packed, len(old) - 1)
        seal = read_json(root / SEAL)
        row = seal["rows"][0]
        row["files"][0]["sha256"] = sha256_file(packed)
        (folder / RECEIPT).write_bytes(canonical_json(row))
        (root / SEAL).write_bytes(canonical_json(seal))
        with self.assertRaisesRegex(ValueError, "archive seal"):
            Archive(root)
        with self.assertRaisesRegex(ValueError, "untrusted archive"):
            build(root)


def control():
    cfg = DFlash2Geometry(
        layers=1,
        swa_pattern=(True,),
        intermediate=32,
        heads=1,
        kv_heads=1,
        head_dim=16,
        selector_rank=0,
        selector_top_k=0,
        conv_kernel_size=0,
    )
    rng = torch.Generator().manual_seed(113)
    weights = {"fc.weight": load_fc_weight()}
    for name, shape in dflash2_shapes(cfg, VOCAB).items():
        if name not in weights:
            weights[name] = (
                torch.ones(shape) if len(shape) == 1 else torch.randn(shape, generator=rng) * 0.015
            )
    emb = torch.randn(1, D, generator=rng).to(BF)
    head = torch.zeros_like(emb)
    model = DFlash2Control(weights, emb, head, 0, cfg, plain=False, gate_up_bits=8, vocab_dtype=BF)
    model.tok_embd = model.tok_embd.expand(VOCAB, -1)
    model.lm_head = model.lm_head.expand(VOCAB, -1)
    model.mask = MASK
    return model


def compact_fc():
    checked(COMPACT, COMPACT_FILE)
    with open_gguf(COMPACT) as reader:
        (t,) = (t for t in reader.tensors if t.name == "fc.weight")
        require(t.tensor_type.name == "Q4_K" and tuple(t.shape) == SHAPE[::-1], "compact geometry")
        w = torch.empty(SHAPE, dtype=torch.float32)
        for i in range(0, D, 64):
            w[i : i + 64].copy_(
                torch.from_numpy(gguf.dequantize(t.data[i : i + 64], t.tensor_type))
            )
    require(fusion_identity(w) == COMPACT_FC, "compact FC identity")
    return w


class Consumer(unittest.TestCase):
    @torch.no_grad()
    def test_forward_and_projection(self):
        model = control()
        config = DFlash2TrainConfig(output=HERE / "unused", updates=1, slots=16, telemetry=False)
        ref = open_synth1(model, config, TAILS)
        corpus = FusedCorpus(Archive(), TAILS)
        trainer = corpus.trainer(model, config)
        raw, _ = sources(verify=False)
        calls = []
        for i in range(4):
            cap, windows, _ = trainer.corpus.sample(i)
            expected, _, _ = ref.corpus.sample(i)
            self.assertEqual(cap.fusion_sha256, FC)
            self.assertTrue(cap.fused)
            anchors = tuple(w.anchor for w in windows)

            def forward(x, fused, tokens=cap.tokens, anchors=anchors):
                with CountFC(model.fusion.operand) as counter:
                    hidden = model.group_hidden(x, tokens, anchors, 16, fused)
                self.assertTrue(torch.isfinite(hidden).all())
                return hidden, counter.calls

            hidden, a = forward(cap.features, cap.fused)
            other, b = forward(expected.features, expected.fused)
            _, c = forward(raw.read(i)[1]["raw"], False)
            self.assertTrue(equal_bits(hidden, other))
            self.assertFalse(equal_bits(hidden, forward(torch.zeros_like(cap.features), True)[0]))
            self.assertEqual((a, b, c), (0, 0, 1))
            calls.append((a, b, c))
        self.assertEqual((trainer.updates, ref.updates), (0, 0))
        ref.verify_frozen()
        trainer.verify_frozen()
        print("bitwise hidden, FC cache/control/raw", calls, "updates", trainer.updates)
        root = shutil.copytree(ROOT, fresh_root(self), dirs_exist_ok=True)
        default = FusedCorpus(Archive(root))
        self.assertEqual(default.ends, (1, 2, 2, 2))
        tail = root / "00003" / PACKED
        flip(tail, tail.stat().st_size - 1)
        with self.assertRaisesRegex(ValueError, "INT8 digest"):
            default.trainer(model, config)
        print("default trainer rejected damage in excluded row 3")
        operand = model.fusion.operand
        operand.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen CPU FC"):
            corpus.trainer(model, config)
        operand.requires_grad_(False)
        model.fusion.operand = compact_fc()
        with self.assertRaisesRegex(ValueError, "model FC differs"):
            corpus.trainer(model, config)
        with self.assertRaisesRegex(ValueError, "fusion table identities differ"):
            DFlash2Trainer(model, corpus, config)
        with self.assertRaisesRegex(ValueError, "buffer mutated"):
            trainer.verify_frozen()
        print("rejected compact Q4_K in adapter and trainer", COMPACT_FC)
        model.fusion.operand = operand
        trainer.verify_frozen()
        old = operand[0, 0].clone()
        operand[0, 0].add_(1)
        with self.assertRaisesRegex(ValueError, "model FC differs"):
            corpus.trainer(model, config)
        operand[0, 0].copy_(old)
        with self.assertRaisesRegex(ValueError, "buffer mutated"):
            trainer.verify_frozen()


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    require(
        os.environ["CUDA_VISIBLE_DEVICES"] == "" and torch.get_num_threads() == 1, "CPU wrapper"
    )
    result = unittest.main(verbosity=2, exit=False)
    group = Path("/sys/fs/cgroup" + Path("/proc/self/cgroup").read_text().strip().split(":")[-1])
    print(
        "peak RSS KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cgroup peak bytes",
        (group / "memory.peak").read_text().strip(),
        "tasks peak",
        (group / "pids.peak").read_text().strip(),
    )
    raise SystemExit(int(not result.result.wasSuccessful()))
