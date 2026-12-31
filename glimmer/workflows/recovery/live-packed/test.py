import json
import shutil
import tempfile
import unittest
from pathlib import Path

import live

from bitdraft.io import canonical_json, file_ref, read_json, sha256_file

D = live.HERE


def pin(phase):
    (result,) = [
        json.loads(line[7:])
        for line in (D / f"{phase}.log").read_text().splitlines()
        if line.startswith("result ")
    ]
    return result["pin"]


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.spec = live.short02()
        cls.seal = pin("full")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=D)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(D / "short02", self.root, dirs_exist_ok=True)
        self.row = self.root / "rows/00000"

    def verify(self):
        return live.run(self.root, self.data, self.spec, "verify", self.seal)

    def test_resume_noop(self):
        before = {p: p.stat().st_mtime_ns for p in self.root.rglob("*")}
        self.assertEqual(self.verify(), self.seal)
        self.assertEqual(
            live.run(self.root, self.data, self.spec, "generate", self.seal), self.seal
        )
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.root.rglob("*")})

    def test_lock(self):
        with live.store.locked(self.root, False), self.assertRaises(BlockingIOError):
            self.verify()

    def test_changes(self):
        for path in (
            self.root / "live.json",
            self.root / "specification.json",
            self.root / "official-nvfp4.json",
            self.root / "protection.json",
            self.root / "complete.json",
            *self.row.iterdir(),
            *(self.root / "shards").iterdir(),
        ):
            with self.subTest(path=path):
                data = path.read_bytes()
                path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                with self.assertRaises(ValueError):
                    self.verify()
                path.write_bytes(data)

    def test_layout(self):
        p = self.row / live.PACKED
        for offset in (0, 32, 133152, -1):
            with self.subTest(offset=offset):
                data = bytearray(p.read_bytes())
                data[offset] ^= 1
                p.write_bytes(data)
                with self.assertRaises(ValueError):
                    self.verify()
                data[offset] ^= 1
                p.write_bytes(data)

    def test_alias(self):
        path = self.row / live.LABELS
        other = self.root / "rows/00001" / live.LABELS
        path.unlink()
        path.hardlink_to(other)
        with self.assertRaisesRegex(ValueError, "bad file"):
            self.verify()
        path.unlink()
        path.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "bad file"):
            self.verify()

    def test_wrong_producer(self):
        with self.assertRaisesRegex(ValueError, "source pin"):
            live.run(
                self.root,
                self.data,
                self.spec | dict(isolation_certified=True),
                "verify",
                self.seal,
            )

    def test_early_and_noncontiguous(self):
        (self.root / live.SEAL).unlink()
        shutil.rmtree(self.root / "shards")
        shutil.rmtree(self.root / "rows/00002")
        with self.assertRaisesRegex(ValueError, "run inventory"):
            self.verify()
        with self.assertRaisesRegex(ValueError, "prefix"):
            live.run(self.root, self.data, self.spec, "generate", pin("first"))

    def test_rehash_prefix(self):
        (self.root / live.SEAL).unlink()
        shutil.rmtree(self.root / "shards")
        for i in range(1, 4):
            shutil.rmtree(self.root / f"rows/{i:05d}")
        receipt = read_json(self.row / live.RECEIPT)
        packed = self.row / live.PACKED
        data = bytearray(packed.read_bytes())
        data[-1] ^= 1
        packed.write_bytes(data)
        receipt["files"][2] = file_ref(packed, self.row)
        (self.row / live.RECEIPT).write_bytes(canonical_json(receipt))
        with self.assertRaisesRegex(ValueError, "external prefix"):
            live.run(self.root, self.data, self.spec, "generate", pin("first"))

    def test_dispatch_and_messages(self):
        path = self.row / live.RECORD
        original = read_json(path)
        for key in ("dispatch", "messages", "counts", "stream_row"):
            with self.subTest(key=key):
                path.write_bytes(canonical_json(original | {key: {}}))
                with self.assertRaises((ValueError, KeyError)):
                    self.verify()

    def test_unsealed_last_row(self):
        (self.root / live.SEAL).unlink()
        shutil.rmtree(self.root / "shards")
        tmp = self.root / "rows/.pending"
        tmp.mkdir()
        (tmp / ".tmp-interrupted").write_bytes(b"interrupted")
        prefix = [
            json.loads(line[4:])["prefix"]
            for line in (D / "full.log").read_text().splitlines()
            if line.startswith("row ")
        ][-1]
        self.assertEqual(live.run(self.root, self.data, self.spec, "generate", prefix), self.seal)
        self.assertFalse(tmp.exists())
        self.assertEqual(sha256_file(self.root / live.SEAL), self.seal)


if __name__ == "__main__":
    unittest.main(verbosity=2)
