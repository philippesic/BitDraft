import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import torch as t
from metrics import summary
from safetensors.torch import save_file

from assets import HERE, TAPS, TARGET_ID, digest, fixture, reviewed, validate
from bitdraft.data.protection import canonical_identity
from bitdraft.io import canonical_json, file_ref


def record(gold, proposals):
    return dict(
        gold=gold,
        proposals=proposals,
        unary=gold,
        target_scaled=gold,
        candidates=[list(range(16)) for _ in gold],
    )


class Cases(unittest.TestCase):
    def test_partial_prefix(self):
        x = [record([1, 2, 3], [1, 4, 3]), record([2, 3], [2, 3]), record([3], [4])]
        result = summary(x, x, 4)
        self.assertEqual(result["proposal_hits"], 4)
        self.assertEqual(result["prefix_accepted"], 3)
        self.assertEqual(result["surviving"][:3], [2, 1, 0])
        self.assertEqual(result["nonoverlap_commits"], [2, 1])
        self.assertEqual(result["unscored_tail"], 1)

    def test_censored(self):
        x = [record(list(range(15)), list(range(15)))]
        result = summary(x, x, 50)
        self.assertEqual(result["mean_committed"], 16)
        self.assertEqual(result["full_mean_committed"], 16)
        self.assertEqual(result["unscored_tail"], 34)

    def test_invalid_stream(self):
        row, data, _, _ = fixture()
        shifted = copy.deepcopy(row)
        shifted["stream"]["supervised_spans"] = [[148, 172]]
        with self.assertRaisesRegex(ValueError, "span"):
            validate(shifted, data)
        sampled = copy.deepcopy(row)
        sampled["stream"]["origin"]["temperature"] = 1.0
        with self.assertRaisesRegex(ValueError, "greedy"):
            validate(sampled, data)
        with self.assertRaisesRegex(ValueError, "stream drift"):
            validate(row, data | dict(stream=data["stream"][1:]))
        with self.assertRaisesRegex(ValueError, "raw"):
            validate(row, data | dict(raw=data["fused"]))

    def test_direct_reader(self):
        row, data, _, _ = fixture()
        ids, p = validate(row, data)
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root = Path(directory)
            d = root / "rows/00003"
            d.mkdir(parents=True)
            settings = dict(
                features="raw",
                hf_outputs=TAPS,
                encoder_norm_eps=1e-5,
                batch=1,
                mlp="native.scaled_mm.NVFP4",
                schedule="fresh-cache full-prompt then one stored answer token per call",
            )
            spec = dict(schema="glimmer-official-direct-v1", target=TARGET_ID, settings=settings)
            (root / "specification.json").write_bytes(canonical_json(spec))
            raw = data["raw"]
            save_file(dict(raw=raw, tokens=ids), d / "capture.safetensors")
            meta = dict(
                stream_row=row,
                index=3,
                run_sha256=canonical_identity(spec),
                generated=ids[p:].tolist() + [200008],
                terminal_id=200008,
                raw_sha256=hashlib.sha256(raw.view(t.uint8).numpy()).hexdigest(),
                counts=dict(embedding_rows=172, lm_head=25, fc=0, a4=3900),
            )
            (d / "record.json").write_bytes(canonical_json(meta))
            files = [file_ref(d / k, d) for k in ("record.json", "capture.safetensors")]
            (d / "receipt.json").write_bytes(canonical_json(files))
            (root / "complete.json").write_bytes(
                canonical_json(
                    dict(run_sha256=canonical_identity(spec), rows=[dict(index=3, files=files)])
                )
            )
            sha = digest(root / "complete.json")
            recovered, values, _, _ = reviewed(root, sha, 3)
            self.assertTrue(t.equal(validate(recovered, values)[0], ids))
            self.assertTrue(t.equal(values["raw"], raw))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                reviewed(root, "0" * 64, 3)
            (d / "record.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "row digest"):
                reviewed(root, sha, 3)


if __name__ == "__main__":
    unittest.main()
