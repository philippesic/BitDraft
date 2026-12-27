import struct
import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np
import torch

from bitdraft.io import Record, integer, read_json, record, sequence
from bitdraft.model.export import export_w1m
from bitdraft.model.shortlist import build_shortlist
from bitdraft.model.weights import load_w1m
from bitdraft.train.fusing import fuse_corpus
from bitdraft.wsp.export import export_wsp_gguf, verify_wsp_gguf
from bitdraft.wsp.formats import (
    apply_sparse_residuals,
    decode_binary_affine,
    decode_int_group,
    decode_matrix,
    decode_two_plane,
    encode_binary_affine,
    encode_int_group,
    encode_sparse_residuals,
    encode_two_plane,
    load_package,
    pack_bits_1,
    pack_int_codes,
    save_package,
    unpack_bits_1,
    unpack_int_codes,
)
from bitdraft.wsp.polish import polish_package
from bitdraft.wsp.quantize import (
    apply_package_to_drafter,
    build_fc_package,
    build_joint_package,
    collect_activations,
    collect_hessians,
    load_release_bundle,
)
from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry


def _first_meta(corpus_json: Path) -> Path:
    return corpus_json.parent / Path(
        str(record(record(sequence(read_json(corpus_json)["records"])[0])["metadata"])["path"])
    )


class TestWspPipeline(unittest.TestCase):
    def test_formats_pack_unpack_and_decode_matrix(self) -> None:
        cpu, gen = torch.device("cpu"), torch.Generator().manual_seed(13)
        signs = torch.where(torch.randn((4, 32), generator=gen) >= 0, 1.0, -1.0)
        self.assertTrue(torch.equal(unpack_bits_1(pack_bits_1(signs), 4, 32), signs))
        for bits in (2, 3, 4):
            codes = torch.randint(0, 1 << bits, (4, 32), generator=gen, dtype=torch.uint8)
            self.assertTrue(
                torch.equal(
                    unpack_int_codes(pack_int_codes(codes, bits), 4, 32, bits).to(torch.uint8),
                    codes,
                )
            )

        w = torch.randn((8, 64), generator=gen) * 0.2
        ba_spec, ba_t = encode_binary_affine(w, group_size=32, n_iters=2)
        ba_rec, _ = decode_binary_affine(ba_spec, ba_t, cpu)
        tp_rec, _ = decode_two_plane(*encode_two_plane(w, group_size=32), cpu)
        ig_spec, ig_t = encode_int_group(w, bits=3, group_size=32)
        ig_rec, _ = decode_int_group(ig_spec, ig_t, cpu)
        self.assertLess((ig_rec - w).square().mean().item(), (tp_rec - w).square().mean().item())
        self.assertLess((tp_rec - w).square().mean().item(), (ba_rec - w).square().mean().item())

        delta = torch.randn((8, 2), generator=gen) * 0.1
        with_sp, _ = apply_sparse_residuals(ig_rec, encode_sparse_residuals(delta, [0, 5]), "", cpu)
        self.assertTrue(
            torch.allclose(with_sp[:, [0, 5]], ig_rec[:, [0, 5]] + delta.half().float())
        )

        merged = {f"m__h0_{k}": v for k, v in ba_t.items()} | {
            f"m__h1_{k}": v for k, v in ig_t.items()
        }
        hm_spec: Record = {"format": "head_mixed", "shape": [16, 64], "parts": [ba_spec, ig_spec]}
        hm_rec, _ = decode_matrix(hm_spec, merged, "m__", torch.zeros((16, 64)), 512, cpu)
        self.assertTrue(torch.equal(hm_rec[:8], ba_rec) and torch.equal(hm_rec[8:], ig_rec))

        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg"
            save_package(pkg, {"name": "demo", "matrices": {"m": hm_spec}}, merged)
            _, loaded = load_package(pkg)
            torch.save(
                dict(loaded) | {"m__h0_packed": loaded["m__h0_packed"] ^ 1}, pkg / "tensors.pt"
            )
            with self.assertRaises(ValueError):
                load_package(pkg)

    def test_wsp_collect_build_and_polish_pipeline(self) -> None:
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(
                layers=1, hidden=256, intermediate=256, heads=4, kv_heads=2, head_dim=64
            )
            inputs = make_tiny_inputs(root, geometry=geom, vocab=48, mask=47, records=2)
            exp_gguf = root / "drafter.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp_gguf
            )
            build_shortlist(exp_gguf, inputs.corpus, root / "sl", size=None, rows_only=True)
            bundle = load_release_bundle(
                root / "sl" / "drafter-shortlist-only.gguf", target_gguf=inputs.vocabulary
            )
            fused_res = fuse_corpus(
                inputs.corpus,
                inputs.baseline,
                root / "fused",
                dtype="f16",
                rows=16,
                device="cpu",
                geometry=geom,
            )
            raw_meta = _first_meta(inputs.corpus)
            fused_meta = _first_meta(Path(str(record(fused_res["corpus"])["path"])))

            hessians, _ = collect_hessians(bundle, [raw_meta], cpu, max_tokens_per_capture=32)
            act_stats, _ = collect_activations(
                bundle, [fused_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
            )
            fc_pkg = build_fc_package(
                root / "fc", bundle, hessians, cpu, raw_captures=[raw_meta], name="fc"
            )
            joint_pkg = build_joint_package(
                root / "joint",
                bundle,
                act_stats,
                [fused_meta],
                cpu,
                fc_package=fc_pkg,
                v0_head5_int4=False,
                slots=4,
                name="joint",
            )
            _, acct = apply_package_to_drafter(joint_pkg, bundle, cpu)
            self.assertIn("fc.weight", record(acct["per_tensor"]))

            for obj in ("mse", "ce"):
                rec = polish_package(
                    joint_pkg,
                    root / f"pol-{obj}",
                    exp_gguf,
                    [fused_meta],
                    steps=2,
                    lr=1e-2,
                    grad_accum=1,
                    seed=7,
                    device="cpu",
                    objective=obj,
                    slots=4,
                    anchors_per_step=2,
                )
                self.assertGreater(float(str(rec["max_param_delta"])), 0.0)

    def test_wsp_export_and_verify_gguf(self) -> None:
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(
                layers=1, hidden=1024, intermediate=256, heads=2, kv_heads=1, head_dim=128
            )
            inputs = make_tiny_inputs(root, geometry=geom, vocab=32, mask=31, records=1)
            exp_gguf = root / "drafter.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp_gguf
            )
            build_shortlist(exp_gguf, inputs.corpus, root / "sl", size=None, rows_only=True)
            base_gguf = root / "sl" / "drafter-shortlist-only.gguf"
            bundle = load_release_bundle(base_gguf, target_gguf=inputs.vocabulary)
            raw_meta = _first_meta(inputs.corpus)
            act_stats, _ = collect_activations(
                bundle, [raw_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
            )
            keep = max(2, len(bundle.shortlist_ids) - 2)
            pkg = build_joint_package(
                root / "pkg",
                bundle,
                act_stats,
                [raw_meta],
                cpu,
                fc_package=None,
                vocab_trim_indices=torch.arange(keep, dtype=torch.int32),
                v0_head5_int4=False,
                slots=4,
                name="exp",
            )
            compact, expanded, sl = root / "c.gguf", root / "e.gguf", root / "s.i32"
            export_wsp_gguf(base_gguf, pkg, compact, expand_f32=expanded, shortlist_i32=sl)
            self.assertEqual(
                list(struct.unpack(f"<{keep}i", sl.read_bytes())), list(bundle.shortlist_ids[:keep])
            )
            self.assertTrue(verify_wsp_gguf(compact, base_gguf, pkg)["shortlist_matches"])
            manifest, pkg_t = load_package(pkg)
            by_name = {t.name: t for t in gguf.GGUFReader(str(expanded)).tensors}
            for mname, raw_spec in record(manifest["matrices"]).items():
                spec = record(raw_spec)
                shape = tuple(integer(v) for v in sequence(spec["shape"]))
                dec, _ = decode_matrix(spec, pkg_t, f"{mname}__", torch.zeros(shape), 0, cpu)
                self.assertTrue(
                    torch.equal(
                        dec,
                        torch.from_numpy(
                            np.array(by_name[mname].data, copy=True).view(np.float32).reshape(shape)
                        ),
                    )
                )
