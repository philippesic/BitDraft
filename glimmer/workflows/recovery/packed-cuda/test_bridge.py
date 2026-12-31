import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from bridge import FC, POLICY, LiveArchive, LivePrefix
from glimmer_writer import codec
from reader import LiveCorpus


class Tests(unittest.TestCase):
    def test_prefix(self):
        run = LiveArchive()
        oracle = LiveCorpus(
            run, replace(POLICY, reuse_row=False, pinned=False), projection_sha256=FC
        )
        with patch.object(codec, "encode_fused_int8_g128", side_effect=AssertionError):
            for depth in (3, 5):
                bank = LivePrefix(
                    run, replace(POLICY, pinned=False), projection_sha256=FC, depth=depth
                )
                self.assertEqual(bank.progress(len(bank)), (2559 * depth, 57, 0, 1))
                self.assertNotEqual(oracle.dataset_sha256, bank.dataset_sha256)
                for cursor in (0, 1, 10, 11, 12, 13, 31, 55, 56, 57, 1):
                    x, w, limit = bank.sample(cursor)
                    y, v, _ = oracle.sample(cursor)
                    self.assertIsNone(limit)
                    self.assertEqual(x, replace(y, features=x.features, windows=w))
                    self.assertTrue(
                        torch.equal(x.features.view(torch.int16), y.features.view(torch.int16))
                    )
                    self.assertEqual(w, tuple(replace(a, labels=a.labels[:depth]) for a in v))
                    self.assertEqual(
                        bank.progress(cursor + 1)[0] - bank.progress(cursor)[0], len(w) * depth
                    )
                    self.assertEqual(len(bank._row), 1)
                    del x, y
                for kwargs in (
                    dict(policy=replace(POLICY, storage="bf16")),
                    dict(projection_sha256="0" * 64),
                    dict(depth=15),
                    dict(policy=replace(POLICY, fixture_width=32)),
                ):
                    with self.assertRaises(ValueError):
                        replace(bank, **kwargs)


if __name__ == "__main__":
    unittest.main()
