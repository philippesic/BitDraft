import filecmp
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import audit as a

NAME = "short02"
BANKS = a.HERE / "banks"
RUN = a.HERE / "run"

FRESH = """
import os, resource, sys
from pathlib import Path
def guard(event, args):
    if event == "open" and isinstance(args[0], str):
        if "int8-store/archives" in args[0]:
            raise AssertionError("opened post-hoc archive")
        if args[0].endswith("capture.safetensors") and args[2] & (os.O_CREAT | os.O_WRONLY | os.O_RDWR):
            raise AssertionError("BF16 disk copy")
sys.addaudithook(guard)
import adapter
for name in ("short02", "mixed01"):
    root = adapter.build(name, Path(sys.argv[1]))
    adapter.verify(root, name)
print("fresh build, archive opens and BF16 writes guarded, peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
"""

CRASH = """
import os, sys, adapter
from pathlib import Path
calls = 0
def stop(frame, event, value):
    global calls
    if frame.f_code is adapter.codec.StreamingFusedInt8Writer.write_chunk.__code__ and event == 'return':
        calls += 1
        if calls == 4:
            print("exiting after chunk four, inside row two")
            os._exit(79)
sys.setprofile(stop)
adapter.build('short02', Path(sys.argv[1]))
"""

BUILD = """
import adapter, sys
from pathlib import Path
adapter.build('short02', Path(sys.argv[1]))
"""

DRIFT = """
import archive, adapter, sys
from pathlib import Path
run = archive.source('short02')
meta = archive.record(run, run.rows[0])
_, labels = run.read(0)
raw = labels.pop('raw').clone()
stage = Path(sys.argv[1])
def reject(reason):
    try:
        adapter.pack_row(stage, run.rows[0], meta, labels, raw.split(31))
    except ValueError as e:
        if reason in str(e) and not list(stage.iterdir()):
            print('rejected', e)
            return
        raise
    raise AssertionError('accepted drift')
labels['answer'][-1].logical_not_()
reject('invalid mask')
labels['answer'][-1].logical_not_()
raw[-1, -1] = 123 if raw[-1,-1] != 123 else 0
reject('raw tap replay')
"""


def snapshot(root):
    return {
        p.relative_to(root): (
            p.stat().st_ino,
            p.stat().st_mtime_ns,
            hashlib.sha256(p.read_bytes()).hexdigest(),
        )
        for p in root.rglob("*")
        if p.is_file()
    }


def flip(path, offset=-1):
    with path.open("r+b") as f:
        if offset < 0:
            offset += path.stat().st_size
        f.seek(offset)
        val = f.read(1)[0]
        f.seek(offset)
        f.write(bytes([val ^ 1]))


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=a.HERE)
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / NAME

    def copy_bank(self):
        shutil.copytree(BANKS / NAME, self.root)

    def test_fresh(self):
        subprocess.run([RUN, "-c", FRESH, self.base], check=True)

    def reject_build(self, reason):
        result = subprocess.run(
            [RUN, "-c", BUILD, self.base], capture_output=True, text=True, check=False
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)

    def test_direct_comparison(self):
        for name, pins in a.PINS.items():
            control = a.HERE.parent / "int8-store" / "archives" / name
            bank = BANKS / name
            files = [p.relative_to(control) for p in control.rglob("*") if p.is_file()]
            self.assertEqual(len(files), 2 + 3 * len(pins["rows"]))
            for path in files:
                self.assertTrue(filecmp.cmp(control / path, bank / path, shallow=False), path)
            size = sum((bank / p).stat().st_size for p in files)
            total = sum(p.stat().st_size for p in bank.rglob("*") if p.is_file())
            print(
                name, len(files), "control files identical", size, "bytes", total, "with metadata"
            )
            self.assertFalse(list(bank.rglob("capture.safetensors")))

    def test_crash(self):
        crash = subprocess.run([RUN, "-c", CRASH, self.base], check=False)
        self.assertEqual(crash.returncode, 79)
        (pending,) = (self.root / ".pending").iterdir()
        self.assertGreater(pending.stat().st_size, a.FIXED)
        self.assertFalse((self.root / a.SEAL).exists())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            a.verify(self.root, NAME)
        first = self.root / "00000"
        old = snapshot(first)
        self.assertEqual(len(old), 4)
        subprocess.run([RUN, "-c", BUILD, self.base], check=True)
        self.assertEqual(old, snapshot(first))
        self.assertFalse((self.root / ".pending").exists())
        a.verify(self.root, NAME)
        before = snapshot(self.root)
        subprocess.run([RUN, "-c", BUILD, self.base], check=True)
        self.assertEqual(before, snapshot(self.root))

    def test_portable(self):
        self.copy_bank()
        for file in ("audit.py", "pins.json"):
            shutil.copyfile(a.HERE / file, self.base / file)
        subprocess.run(
            [sys.executable, "-IBS", "audit.py", NAME, "--root", NAME], cwd=self.base, check=True
        )

    def test_corruption(self):
        self.copy_bank()
        row = self.root / "00000"
        for path, offset in [
            (self.root / a.SEAL, 0),
            (self.root / a.SPEC, 0),
            (self.root / "origin/shards/streams-00000.json", 2),
            (row / a.PACKED, 0),
            (row / a.PACKED, 32),
            (row / a.PACKED, a.FIXED),
            (row / a.PACKED, -1),
            (row / a.LABELS, -1),
            (row / a.RECORD, -1),
            (row / a.RECEIPT, 0),
        ]:
            flip(path, offset)
            with self.assertRaisesRegex(ValueError, "digest"):
                a.verify(self.root, NAME)
            flip(path, offset)
        with a.lock(self.root, True), self.assertRaises(BlockingIOError):
            a.verify(self.root, NAME)
        (self.root / a.SEAL).unlink()
        flip(row / a.PACKED)
        receipt = json.loads((row / a.RECEIPT).read_bytes())
        receipt["files"][0]["sha256"] = hashlib.sha256((row / a.PACKED).read_bytes()).hexdigest()
        (row / a.RECEIPT).write_text(
            json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n"
        )
        self.reject_build("digest")
        self.assertFalse((self.root / a.SEAL).exists())

    def test_missing_and_links(self):
        self.copy_bank()
        row = self.root / "00000"
        row.rename(self.base / "saved")
        self.reject_build("non-contiguous")
        row.symlink_to(self.base / "saved")
        self.reject_build("bad directory")
        (self.root / a.SEAL).unlink()
        (self.root / ".pending").symlink_to(self.base / "saved")
        old = snapshot(self.base / "saved")
        self.reject_build("bad directory")
        self.assertEqual(old, snapshot(self.base / "saved"))

    def test_live_input_drift(self):
        subprocess.run([RUN, "-c", DRIFT, self.base], check=True)

    def test_plan(self):
        plan = a.capacity()
        self.assertEqual(plan["taps"], 15_121_094 * 33800 + 10_000 * 133152)
        self.assertLess(sum(plan.values()), 499 * a.GIB)
        with self.assertRaises(ValueError):
            a.capacity(8193, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
