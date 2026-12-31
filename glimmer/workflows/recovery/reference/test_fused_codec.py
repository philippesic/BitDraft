import copy
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
import torch

import bitdraft.data.isolation as isolation
from bitdraft.cli import main as cli_main
from bitdraft.config import (
    Features,
    Grouping,
    Optimization,
    Sample,
    Schedule,
    TrainConfig,
    default_step_sizes,
)
from bitdraft.data.protection import canonical_identity
from bitdraft.data.replay import replay_and_fuse
from bitdraft.data.streams import provenance, publish_shard, shard_binding, token_stream
from bitdraft.data.writer import screen_row, stream_aliases
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    canonical_json,
    file_ref,
    integer,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
    write_json,
)
from bitdraft.model.shortlist import label_frequencies
from bitdraft.supervision import prompt_identity, record_names
from bitdraft.train.dataset import (
    FUSED_SEMANTICS,
    TAPS,
    TrainingCorpus,
    load_capture,
    verify_fused_corpus,
)
from bitdraft.train.fused_codec import (
    CODEC_DTYPE,
    CODEC_FILENAME,
    CODEC_HEADER_BYTES,
    ChannelScaleAccumulator,
    StreamingFusedInt8Writer,
    codec_file_info,
    compress_fused_corpus,
    decode_fused_int8_g128,
    encode_fused_int8_g128,
    encoded_byte_size,
    fit_channel_scales,
    load_channel_scales,
    reset_feature_load_stats,
    snapshot_feature_load_stats,
    verify_self_contained_layout,
)
from bitdraft.train.fusing import fuse_corpus
from bitdraft.train.trainer import run_training
from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry


def _make_train_cfg(
    *,
    source: Path,
    baseline: Path,
    vocabulary: Path,
    corpus: Path,
    output: Path,
    geometry: Record,
    updates: int = 4,
    mode: str = "fresh",
    parent: Path | None = None,
    checkpoint_every: int = 2,
    binary_update: str = "guarded",
    calibration: Sample | None = None,
    calibration_corpus: Path | None = None,
) -> TrainConfig:
    return TrainConfig(
        source=source,
        baseline=baseline,
        vocabulary=vocabulary,
        corpus=corpus,
        output=output,
        mode="fresh"
        if mode == "fresh"
        else "resume"
        if mode == "resume"
        else "continue"
        if mode == "continue"
        else "branch",
        parent=parent,
        device="cpu",
        seed=8101,
        updates=updates,
        slots=4,
        min_labels=3,
        grouping=Grouping(max_windows=8, activation_bytes=1024**3, device_bytes=2 * 1024**3),
        optimization=Optimization(
            step_sizes=default_step_sizes(),
            schedule=Schedule(decay="constant"),
            latent_multiple=3.0,
        ),
        features=Features(),
        calibration=calibration,
        calibration_corpus=calibration_corpus,
        checkpoint_every=checkpoint_every,
        keep_checkpoints=4,
        geometry=geometry,
        binary_update="guarded"
        if binary_update == "guarded"
        else "recompute"
        if binary_update == "recompute"
        else "reference",
        telemetry=False,
    )


class TestFusedCodec(unittest.TestCase):
    def test_roundtrip_spikes_zero_rows_and_integrity_checks(self) -> None:
        rng = np.random.default_rng(42)
        tokens, hidden, group_size = 96, 256, 128
        x = rng.normal(0.0, 4.0, size=(tokens, hidden)).astype(np.float32)
        x[:, [0, 7, 130]] *= 12.0
        x[0, :] = 0.0
        x_f16 = x.astype(np.float16)
        ch_rms = np.sqrt(np.mean(x_f16.astype(np.float64) ** 2, axis=0)).astype(np.float32)
        ch_scale = np.sqrt(np.maximum(ch_rms, 1e-2)).astype(np.float32)

        payload = encode_fused_int8_g128(x_f16, ch_scale, group_size=group_size)
        self.assertEqual(len(payload), encoded_byte_size(tokens, hidden, group_size))
        self.assertLess(len(payload), int(x_f16.nbytes * 0.56))

        decoded = decode_fused_int8_g128(
            payload,
            expected_tokens=tokens,
            expected_hidden=hidden,
            expected_group_size=group_size,
        )
        self.assertEqual(decoded.dtype, torch.float16)
        self.assertEqual(tuple(decoded.shape), (tokens, hidden))
        self.assertTrue(bool((decoded[0] == 0).all()))

        orig32 = x_f16.astype(np.float32)
        dec32 = decoded.numpy().astype(np.float32)
        rel_l2 = float(np.linalg.norm(dec32 - orig32) / np.linalg.norm(orig32))
        spike_l2 = float(
            np.linalg.norm(dec32[:, [0, 7, 130]] - orig32[:, [0, 7, 130]])
            / np.linalg.norm(orig32[:, [0, 7, 130]])
        )
        self.assertLess(rel_l2, 0.01)
        self.assertLess(spike_l2, 0.005)

        bad_magic = b"BADMAGIC" + payload[8:]
        with self.assertRaises(ValueError):
            decode_fused_int8_g128(
                bad_magic,
                expected_tokens=tokens,
                expected_hidden=hidden,
                expected_group_size=group_size,
            )
        with self.assertRaises(ValueError):
            decode_fused_int8_g128(
                payload[:-1],
                expected_tokens=tokens,
                expected_hidden=hidden,
                expected_group_size=group_size,
            )
        with self.assertRaises(ValueError):
            decode_fused_int8_g128(
                payload,
                expected_tokens=tokens,
                expected_hidden=hidden,
                expected_group_size=group_size,
                expected_scale_sha256="0" * 64,
            )

        # Boundary FP16 value 65504.0 must decode cleanly without FP16 overflow
        max_arr = np.full((2, hidden), 65504.0, dtype=np.float16)
        unit_scale = np.ones(hidden, dtype=np.float32)
        max_pl = encode_fused_int8_g128(max_arr, unit_scale, group_size=group_size)
        dec_max = decode_fused_int8_g128(
            max_pl, expected_tokens=2, expected_hidden=hidden, expected_group_size=group_size
        )
        self.assertTrue(bool(torch.isfinite(dec_max).all()))
        self.assertEqual(float(dec_max.max()), 65504.0)

        # Negative FP16 group scale must be rejected explicitly
        tampered = bytearray(max_pl)
        gscale_off = CODEC_HEADER_BYTES + hidden * 4
        neg_one = np.array([-1.0], dtype=np.dtype("<f2")).tobytes()
        tampered[gscale_off : gscale_off + 2] = neg_one
        with self.assertRaises(ValueError):
            decode_fused_int8_g128(
                tampered, expected_tokens=2, expected_hidden=hidden, expected_group_size=group_size
            )

        # codec_file_info must require scale_sha256, group_size=128, power=0.5, and matching scale
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / CODEC_FILENAME
            fpath.write_bytes(max_pl)
            files_map: dict[str, tuple[Path, str | None]] = {
                CODEC_FILENAME: (fpath, sha256_file(fpath))
            }
            good_sha = "a" * 64
            base_meta: Record = {
                "feature_codec": {
                    "format": CODEC_DTYPE,
                    "file": CODEC_FILENAME,
                    "group_size": 128,
                    "power": 0.5,
                    "scale_sha256": good_sha,
                }
            }
            _, _, gs, s_sha = codec_file_info(
                base_meta, files_map, 2, hidden, expected_scale_sha256=good_sha
            )
            self.assertEqual((gs, s_sha), (128, good_sha))
            for bad_codec in (
                {"format": CODEC_DTYPE, "file": CODEC_FILENAME, "group_size": 128, "power": 0.5},
                {
                    "format": CODEC_DTYPE,
                    "file": CODEC_FILENAME,
                    "group_size": 64,
                    "power": 0.5,
                    "scale_sha256": good_sha,
                },
                {
                    "format": CODEC_DTYPE,
                    "file": CODEC_FILENAME,
                    "group_size": 128,
                    "power": 1.0,
                    "scale_sha256": good_sha,
                },
                {
                    "format": CODEC_DTYPE,
                    "file": "other.bin",
                    "group_size": 128,
                    "power": 0.5,
                    "scale_sha256": good_sha,
                },
            ):
                with self.assertRaises(ValueError):
                    codec_file_info({"feature_codec": bad_codec}, files_map, 2, hidden)
            with self.assertRaises(ValueError):
                codec_file_info(base_meta, files_map, 2, hidden, expected_scale_sha256="b" * 64)

    def test_portable_move_delete_originals_exact_resume_and_scale_transfer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(layers=1)
            build_dir = root / "build"
            inputs = make_tiny_inputs(build_dir / "raw", geometry=geom, records=3)
            # Keep model weights in a separate directory so we can delete build_dir completely.
            models_dir = root / "models"
            models_dir.mkdir()
            src_gguf = models_dir / "source.gguf"
            base_gguf = models_dir / "baseline.gguf"
            vocab_gguf = models_dir / "vocab.gguf"
            shutil.copy2(inputs.source, src_gguf)
            shutil.copy2(inputs.baseline, base_gguf)
            shutil.copy2(inputs.vocabulary, vocab_gguf)

            fused_dir = build_dir / "fused_f16"
            fuse_corpus(
                inputs.corpus,
                base_gguf,
                fused_dir,
                dtype="f16",
                device="cpu",
                geometry=geom,
            )
            f16_manifest = fused_dir / "corpus.json"
            comp_dir = build_dir / "fused_i8g128"

            # Reject unsupported group_size / power for int8_g128_sqrt_v1
            with self.assertRaises(ValueError):
                compress_fused_corpus(
                    f16_manifest, build_dir / "bad_gs", hidden=geom.hidden, group_size=64
                )
            with self.assertRaises(ValueError):
                compress_fused_corpus(
                    f16_manifest, build_dir / "bad_pow", hidden=geom.hidden, power=1.0
                )

            report = compress_fused_corpus(
                f16_manifest,
                comp_dir,
                hidden=geom.hidden,
                fit_stride=1,
            )
            comp_manifest = Path(str(report["output_corpus"]))
            self.assertEqual(report["train_records"], 3)
            self.assertTrue(bool(report["self_contained"]))
            self.assertLess(float(str(report["rmsnorm_rel_l2"])), 0.01)
            self.assertNotIn(str(build_dir), (comp_dir / "corpus.json").read_text(encoding="utf-8"))
            self.assertNotIn(
                str(build_dir), (comp_dir / "codec-scale.json").read_text(encoding="utf-8")
            )
            self.assertNotIn(
                str(build_dir), (comp_dir / "compression-report.json").read_text(encoding="utf-8")
            )

            # Check f16 vs compressed schedule & frequencies before deleting build_dir.
            f16_freqs = label_frequencies(f16_manifest)
            with (
                TrainingCorpus(f16_manifest, seed=8101, shape=geom, slots=4, min_labels=3) as c16,
                TrainingCorpus(comp_manifest, seed=8101, shape=geom, slots=4, min_labels=3) as c8,
            ):
                self.assertEqual(c16.count, c8.count)
                self.assertEqual(c16.unique_positions, c8.unique_positions)
                self.assertEqual(c16.groups_per_pass, c8.groups_per_pass)
                self.assertEqual(c16.fusion_sha256, c8.fusion_sha256)
                expected_schedule = [c16.group(step) for step in range(c16.groups_per_pass)]
                self.assertEqual(
                    expected_schedule, [c8.group(step) for step in range(c8.groups_per_pass)]
                )

            reset_feature_load_stats()
            res_f16 = run_training(
                _make_train_cfg(
                    source=src_gguf,
                    baseline=base_gguf,
                    vocabulary=vocab_gguf,
                    corpus=f16_manifest,
                    output=root / "fit_f16",
                    geometry=geom.to_dict(),
                    updates=4,
                    checkpoint_every=2,
                )
            )
            f16_stats = snapshot_feature_load_stats()
            self.assertIn("fused_float16:unscreened", f16_stats)
            self.assertNotIn(f"{CODEC_DTYPE}:unscreened", f16_stats)
            f16_ckpt = root / "fit_f16" / "checkpoints" / "step-0000002.pt"

            # Build a second independent corpus to verify scale-file transfer AFTER deleting first originals.
            inputs2 = make_tiny_inputs(root / "second_raw", geometry=geom, records=2, seed=99)
            fused2_dir = root / "second_fused"
            fuse_corpus(
                inputs2.corpus,
                base_gguf,
                fused2_dir,
                dtype="f16",
                device="cpu",
                geometry=geom,
            )

            # Move compressed corpus to a completely different nested path & DELETE all original raw/fused files!
            moved_dir = root / "relocated" / "deep" / "portable_corpus"
            moved_dir.parent.mkdir(parents=True)
            shutil.move(str(comp_dir), str(moved_dir))
            shutil.rmtree(build_dir)
            moved_manifest = moved_dir / "corpus.json"

            # Full self-containment + TrainingCorpus + decode verification after moving & deleting originals.
            verified = verify_fused_corpus(moved_manifest, shape=geom, slots=4, min_labels=3)
            self.assertEqual(verified["status"], "verified")
            self.assertTrue(bool(verified["self_contained"]))
            self.assertEqual(verified["external_refs"], 0)
            self.assertEqual(verified["decoded_records"], 3)
            self.assertEqual(verified["scale_sha256"], report["scale_sha256"])
            self.assertEqual(label_frequencies(moved_manifest), f16_freqs)

            with TrainingCorpus(
                moved_manifest, seed=8101, shape=geom, slots=4, min_labels=3, verify=True
            ) as c_moved:
                self.assertEqual(
                    expected_schedule,
                    [c_moved.group(step) for step in range(c_moved.groups_per_pass)],
                )

            # Cross-format resume must fail closed (f16 checkpoint on i8g128 corpus).
            with self.assertRaisesRegex(ValueError, "resume dataset mismatch"):
                run_training(
                    _make_train_cfg(
                        source=src_gguf,
                        baseline=base_gguf,
                        vocabulary=vocab_gguf,
                        corpus=moved_manifest,
                        output=root / "cross_fmt_resume",
                        geometry=geom.to_dict(),
                        updates=4,
                        mode="resume",
                        parent=f16_ckpt,
                    )
                )

            # Uninterrupted fresh fit on the moved compressed corpus.
            reset_feature_load_stats()
            whole = run_training(
                _make_train_cfg(
                    source=src_gguf,
                    baseline=base_gguf,
                    vocabulary=vocab_gguf,
                    corpus=moved_manifest,
                    output=root / "fit_moved_whole",
                    geometry=geom.to_dict(),
                    updates=4,
                    checkpoint_every=2,
                )
            )
            whole_stats = snapshot_feature_load_stats()
            self.assertIn(f"{CODEC_DTYPE}:unscreened", whole_stats)
            self.assertNotIn("fused_float16:unscreened", whole_stats)
            self.assertEqual(res_f16["updates"], whole["updates"])
            self.assertEqual(
                record(res_f16["clocks"])["observed_labels"],
                record(whole["clocks"])["observed_labels"],
            )
            self.assertLess(
                abs(float(str(res_f16["last_loss"])) - float(str(whole["last_loss"]))), 0.05
            )

            # Move BOTH the compressed corpus AND step-2 checkpoint to a brand-new root and exact-resume!
            step2_ckpt = root / "fit_moved_whole" / "checkpoints" / "step-0000002.pt"
            resume_stage = root / "third_host" / "resume_stage"
            resume_stage.mkdir(parents=True)
            relocated_corpus_2 = resume_stage / "corpus_copy"
            shutil.move(str(moved_dir), str(relocated_corpus_2))
            relocated_ckpt = resume_stage / "step-0000002.pt"
            shutil.copy2(step2_ckpt, relocated_ckpt)
            shutil.rmtree(root / "relocated")
            shutil.rmtree(root / "fit_moved_whole")

            reset_feature_load_stats()
            resumed = run_training(
                _make_train_cfg(
                    source=src_gguf,
                    baseline=base_gguf,
                    vocabulary=vocab_gguf,
                    corpus=relocated_corpus_2 / "corpus.json",
                    output=resume_stage / "resumed_out",
                    geometry=geom.to_dict(),
                    updates=4,
                    mode="resume",
                    parent=relocated_ckpt,
                    checkpoint_every=2,
                )
            )
            resumed_stats = snapshot_feature_load_stats()
            self.assertIn(f"{CODEC_DTYPE}:unscreened", resumed_stats)
            self.assertNotIn("fused_float16:unscreened", resumed_stats)
            self.assertEqual(resumed["outcome"], "budget-reached")
            self.assertEqual(resumed["last_loss"], whole["last_loss"])
            self.assertEqual(resumed["updates"], whole["updates"])
            self.assertEqual(resumed["cursor"], whole["cursor"])
            self.assertEqual(
                record(resumed["clocks"])["observed_labels"],
                record(whole["clocks"])["observed_labels"],
            )
            self.assertEqual(
                record(resumed["clocks"])["dataset"],
                record(whole["clocks"])["dataset"],
            )
            self.assertEqual(
                record(resumed["export"])["sha256"],
                record(whole["export"])["sha256"],
            )

            # Out-of-sample frozen scale transfer via --scale-file (from moved portable corpus, no old f16!).
            comp2_dir = resume_stage / "second_i8g128"
            report2 = compress_fused_corpus(
                fused2_dir / "corpus.json",
                comp2_dir,
                scale_file=relocated_corpus_2 / "codec-scale.json",
                hidden=geom.hidden,
            )
            self.assertEqual(report2["scale_sha256"], report["scale_sha256"])
            shutil.rmtree(root / "second_raw")
            shutil.rmtree(fused2_dir)
            ver2 = verify_fused_corpus(comp2_dir / "corpus.json", shape=geom, slots=4, min_labels=3)
            self.assertEqual(ver2["scale_sha256"], report["scale_sha256"])
            self.assertEqual(ver2["decoded_records"], 2)

            # Continue training from step-2 checkpoint onto a second moved compressed corpus!
            continued = run_training(
                _make_train_cfg(
                    source=src_gguf,
                    baseline=base_gguf,
                    vocabulary=vocab_gguf,
                    corpus=comp2_dir / "corpus.json",
                    output=resume_stage / "continued_out",
                    geometry=geom.to_dict(),
                    updates=4,
                    mode="continue",
                    parent=relocated_ckpt,
                    checkpoint_every=2,
                )
            )
            self.assertEqual(continued["outcome"], "budget-reached")
            self.assertEqual(continued["updates"], 4)


def _setup_screened_13_fused_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    geom = tiny_geometry(layers=1)
    raw_inputs = make_tiny_inputs(tmp_path / "base_inputs", geometry=geom, records=3, seed=23)
    iso_dir = tmp_path / "iso_anchor"
    iso_dir.mkdir()
    snapshot = iso_dir / "snapshot.jsonl"
    vocab = [chr(97 + (i % 26)) + str(i) for i in range(64)]
    docs = [
        dict(role="policy", row=dict(vocab=vocab, excluded=["hidden-alias"], suite=["suite-key"]))
    ]
    snapshot.write_bytes(b"".join(canonical_json(r) for r in docs))
    monkeypatch.setattr(isolation, "CURRENT", iso_dir / "active.json")
    monkeypatch.setattr(isolation, "SNAPSHOT", sha256_file(snapshot))

    raw_corpus = read_json(raw_inputs.corpus)
    raw_rows = [record(r) for r in sequence(raw_corpus["records"])]

    # Build 2 fit rows and 1 calibration row with mutual protections.
    prompt_hashes: list[str] = []
    metas: list[Record] = []
    for row in raw_rows:
        m = read_json(resolve_ref(row["metadata"], raw_inputs.corpus.parent, verify=True))
        metas.append(m)
        prompt_hashes.append(prompt_identity(m))

    fit_protected = sorted(
        {
            "heldout24",
            "hidden-alias",
            prompt_hashes[2],
            *record_names(raw_rows[2]),
            "alias-2",
            "key-2",
        }
    )
    cal_protected = sorted(
        {
            "heldout24",
            "hidden-alias",
            prompt_hashes[0],
            prompt_hashes[1],
            *record_names(raw_rows[0]),
            *record_names(raw_rows[1]),
            "alias-0",
            "key-0",
            "alias-1",
            "key-1",
        }
    )

    bank_rows: list[Record] = []
    for idx, (row, meta, phash) in enumerate(zip(raw_rows, metas, prompt_hashes, strict=True)):
        purpose = "calibration" if idx == 2 else "fit"
        prot = cal_protected if purpose == "calibration" else fit_protected
        base_bank: Record = dict(
            id=row["id"],
            role="train",
            group=row["group"],
            aliases=[f"alias-{idx}"],
            source="synthetic",
            source_key=f"key-{idx}",
            ancestry="verified",
            category=row["topic"],
            topic=row["topic"],
            token_sha256=phash,
            input_tokens=integer(meta["prompt_tokens"]),
            template_sha256="c" * 64,
            thinking=False,
            messages=[dict(role="user", content=f"unique synthetic prompt number {idx}")],
        )
        bank_rows.append(screen_row(base_bank, isolation.TARGET, canonical_identity(prot), purpose))

    bank_path = iso_dir / "bank.jsonl"
    bank_path.write_bytes(b"".join(canonical_json(r) for r in bank_rows))

    # Build authenticated writer shard with specification + receipt.
    writer_dir = iso_dir / "writer"
    shards_dir = writer_dir / "shards"
    shards_dir.mkdir(parents=True)
    writer_spec = write_json(
        writer_dir / "specification.json",
        dict(schema="token-writer-v1", target_sha256=isolation.TARGET, seed=8101),
    )
    shard_records: list[Record] = []
    shard_prov: Record = {}
    for brow, meta in zip(bank_rows, metas, strict=True):
        toks = [integer(v) for v in sequence(meta["input_tokens"])]
        ptoks = integer(meta["prompt_tokens"])
        sc = record(brow["screen"])
        bank_row_sha = canonical_identity(brow)
        source_row: Record = {
            "bank_row_sha256": bank_row_sha,
            "input_tokens": ptoks,
            "screen_sha256": canonical_identity(sc),
            "template_sha256": brow["template_sha256"],
            "thinking": False,
            "token_sha256": brow["token_sha256"],
        }
        stream_obj: Record = {
            "schema": "token-stream-v1",
            "id": brow["id"],
            "target_sha256": isolation.TARGET,
            "template_sha256": brow["template_sha256"],
            "thinking": False,
            "tokens": toks,
            "tokens_sha256": canonical_identity({"tokens": toks}),
            "prompt_tokens": ptoks,
            "supervised_spans": [[ptoks - 1, len(toks) - 1]],
            "origin": {
                "route": "bank-writing-v1",
                "stop_type": "eos",
                "output_cap": len(toks) - ptoks,
                "truncated": False,
                "temperature": 0.0,
            },
        }
        shard_records.append(
            {
                "id": brow["id"],
                "role": "train",
                "group": brow["group"],
                "topic": brow["topic"],
                "source": brow["source"],
                "aliases": stream_aliases(brow),
                "ancestry": "verified",
                "prior_use": "unknown",
                "screen": sc,
                "source_row": source_row,
                "stream": stream_obj,
            }
        )
        shard_prov[string(brow["id"])] = provenance(brow)

    shard_path = shards_dir / "streams-00001.json"
    shard_payload = canonical_json(
        {
            "schema": "token-stream-bank-v1",
            "target_sha256": isolation.TARGET,
            "protected": fit_protected,
            "skipped": [],
            "provenance": shard_prov,
            "records": shard_records,
        }
    )
    publish_shard(
        shard_path,
        shard_payload,
        shard_binding(read_json(writer_spec), [string(r["id"]) for r in shard_records]),
    )

    spec_path = write_json(
        iso_dir / "spec.json",
        dict(
            schema=isolation.POLICY,
            snapshot=file_ref(snapshot, iso_dir),
            banks=[file_ref(bank_path, iso_dir)],
            workloads=[],
            dev=[],
            streams=[file_ref(shard_path, iso_dir)],
        ),
    )
    audit_res = isolation.audit(spec_path, iso_dir / "first")
    assert audit_res["groups"] == 0
    review_path = write_json(
        iso_dir / "review.json",
        dict(
            reviewer="pytest",
            report_sha256=audit_res["report"],
            semantic_review="clear",
            false_positives={},
        ),
    )
    assert (
        isolation.audit(spec_path, iso_dir / "second", review_path, activate=True)["status"]
        == "active"
    )

    # Build source fused.f16 corpora (fit + calibration) with separate raw/ + fused/ layout matching real 1.3.
    orig_tree = tmp_path / "orig_tree"
    raw_dir = orig_tree / "raw"
    fused_fit_dir = orig_tree / "fused_fit"
    fused_cal_dir = orig_tree / "fused_cal"
    raw_dir.mkdir(parents=True)
    fused_fit_dir.mkdir(parents=True)
    fused_cal_dir.mkdir(parents=True)

    # First fuse raw_inputs to get valid fused.f16 arrays + fusion_sha256.
    tmp_fused = tmp_path / "tmp_fused"
    fuse_corpus(
        raw_inputs.corpus, raw_inputs.baseline, tmp_fused, dtype="f16", device="cpu", geometry=geom
    )
    tmp_f_manifest = read_json(tmp_fused / "corpus.json")
    fusion_block = record(tmp_f_manifest["fusion"])
    fusion_sha = string(fusion_block["sha256"])

    fit_entries: list[Record] = []
    cal_entries: list[Record] = []
    for idx, (srec, tmp_row) in enumerate(
        zip(shard_records, sequence(tmp_f_manifest["records"]), strict=True)
    ):
        rec_id = string(srec["id"])
        tmp_r = record(tmp_row)
        tmp_meta = read_json(resolve_ref(tmp_r["metadata"], tmp_fused, verify=True))
        tmp_f16 = resolve_ref(sequence(tmp_r["files"])[0], tmp_fused, verify=True)

        # Raw capture.json in orig_tree/raw/<rec_id>/capture.json
        raw_cell = raw_dir / rec_id
        raw_cell.mkdir(parents=True)
        raw_cap_doc = {
            "prompt_tokens": tmp_meta["prompt_tokens"],
            "input_tokens": tmp_meta["input_tokens"],
            "logit_positions": tmp_meta["logit_positions"],
            "greedy_ids": tmp_meta["greedy_ids"],
            "eog_ids": tmp_meta["eog_ids"],
            "taps": list(TAPS),
            "feature_semantics": FUSED_SEMANTICS,
            "feature_dtype": "float16",
        }
        raw_cap_path = atomic_write_bytes(raw_cell / "capture.json", canonical_json(raw_cap_doc))

        target_dir = fused_cal_dir if idx == 2 else fused_fit_dir
        cell_dir = target_dir / f"cell-{idx}"
        cell_dir.mkdir(parents=True)
        cell_f16 = cell_dir / "fused.f16"
        shutil.copy2(tmp_f16, cell_f16)
        cell_cap = atomic_write_bytes(cell_dir / "capture.json", raw_cap_path.read_bytes())
        cell_src = atomic_write_bytes(cell_dir / "source.json", canonical_json(srec["source_row"]))
        cell_val = atomic_write_bytes(
            cell_dir / "validation.json",
            canonical_json(
                {"status": "passed", "supervision_windows": 5, "materialized_bytes": 100}
            ),
        )
        tok_tuple = tuple(integer(v) for v in sequence(tmp_meta["input_tokens"]))
        ptoks = integer(tmp_meta["prompt_tokens"])
        cell_ts = atomic_write_bytes(
            cell_dir / "token-stream.json",
            canonical_json(
                token_stream(
                    rec_id,
                    tok_tuple,
                    ((ptoks - 1, len(tok_tuple) - 1),),
                    ptoks,
                    isolation.TARGET,
                    record(srec["source_row"]),
                    {
                        "route": "token-replay-v1",
                        "chunk": 32,
                        "source_metadata": file_ref(shard_path, cell_dir),
                    },
                )
            ),
        )
        cell_meta_doc = tmp_meta | {
            "target_sha256": isolation.TARGET,
            "screen_sha256": canonical_identity(srec["screen"]),
            "raw_capture": file_ref(raw_cap_path, cell_dir),
            "token_replay": {
                "source_metadata": file_ref(shard_path, cell_dir),
                "tokens_sha256": record(srec["stream"])["tokens_sha256"],
            },
            "fusion_sha256": fusion_sha,
            "feature_dtype": "float16",
            "feature_semantics": FUSED_SEMANTICS,
        }
        cell_meta_path = atomic_write_bytes(
            cell_dir / "fused-metadata.json", canonical_json(cell_meta_doc)
        )
        entry: Record = {
            "id": rec_id,
            "source": srec["source"],
            "group": srec["group"],
            "topic": srec["topic"],
            "aliases": srec["aliases"],
            "role": "train",
            "ancestry": "verified",
            "prior_use": "unknown",
            "screen": srec["screen"],
            "metadata": file_ref(cell_meta_path, target_dir),
            "files": [
                file_ref(cell_f16, target_dir),
                file_ref(cell_cap, target_dir),
                file_ref(cell_src, target_dir),
                file_ref(cell_ts, target_dir),
                file_ref(cell_val, target_dir),
            ],
        }
        if idx == 2:
            cal_entries.append(entry)
        else:
            fit_entries.append(entry)

    fit_manifest = write_json(
        fused_fit_dir / "corpus.json",
        {
            "schema": "fused-corpus-v1",
            "target_sha256": isolation.TARGET,
            "protected": fit_protected,
            "expected_train": len(fit_entries),
            "fusion": {"sha256": fusion_sha},
            "records": fit_entries,
        },
    )
    cal_manifest = write_json(
        fused_cal_dir / "corpus.json",
        {
            "schema": "fused-corpus-v1",
            "target_sha256": isolation.TARGET,
            "protected": cal_protected,
            "expected_train": len(cal_entries),
            "fusion": {"sha256": fusion_sha},
            "records": cal_entries,
        },
    )
    shutil.rmtree(tmp_fused)
    return {
        "source": raw_inputs.source,
        "baseline": raw_inputs.baseline,
        "vocabulary": raw_inputs.vocabulary,
        "orig_tree": orig_tree,
        "fit_manifest": fit_manifest,
        "cal_manifest": cal_manifest,
        "shard_path": shard_path,
        "iso_dir": iso_dir,
    }


def test_screened_13_isolation_portability_move_delete_and_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    geom = tiny_geometry(layers=1)
    fx = _setup_screened_13_fused_fixture(tmp_path, monkeypatch)
    fit_manifest = fx["fit_manifest"]
    cal_manifest = fx["cal_manifest"]

    # 1. Isolation enforcement inside fit_channel_scales and compress_fused_corpus:
    # Calibration corpus refused for scale fitting AND for compression (even with valid fit scale_source!).
    with pytest.raises(ValueError, match="screen"):
        fit_channel_scales(cal_manifest, hidden=geom.hidden, stride=1)
    with pytest.raises(ValueError, match="screen"):
        compress_fused_corpus(
            cal_manifest,
            tmp_path / "bad_cal_comp",
            scale_source=fit_manifest,
            hidden=geom.hidden,
            fit_stride=1,
        )

    # Unscreened 1.3 record refused.
    unscreened_doc = read_json(fit_manifest)
    unscreened_row = dict(record(sequence(unscreened_doc["records"])[0]))
    unscreened_row.pop("screen")
    unscreened_path = write_json(
        fit_manifest.parent / "unscreened.json",
        unscreened_doc | {"records": [unscreened_row], "expected_train": 1},
    )
    with pytest.raises(ValueError, match="screened TRAIN"):
        compress_fused_corpus(unscreened_path, tmp_path / "bad_unscreened", hidden=geom.hidden)

    # Tampered source.json with protected/heldout identity refused before reading feature bytes.
    bad_src_dir = tmp_path / "bad_src_corpus"
    shutil.copytree(fit_manifest.parent, bad_src_dir)
    bad_doc = read_json(bad_src_dir / "corpus.json")
    bad_r0 = dict(record(sequence(bad_doc["records"])[0]))
    src_json_path = resolve_ref(sequence(bad_r0["files"])[2], bad_src_dir, verify=True)
    assert src_json_path.name == "source.json"
    tampered_src = read_json(src_json_path) | {"repository": "heldout24/leaked"}
    atomic_write_bytes(src_json_path, canonical_json(tampered_src))
    bad_files = list(sequence(bad_r0["files"]))
    bad_files[2] = file_ref(src_json_path, bad_src_dir)
    bad_r0["files"] = bad_files
    bad_doc["records"] = [bad_r0, sequence(bad_doc["records"])[1]]
    write_json(bad_src_dir / "corpus.json", bad_doc)
    with pytest.raises(ValueError, match="protected source"):
        compress_fused_corpus(
            bad_src_dir / "corpus.json", tmp_path / "bad_src_out", hidden=geom.hidden
        )
    shutil.rmtree(bad_src_dir)
    unscreened_path.unlink()

    # 2. Positive screened compression -> move -> DELETE orig_tree (raw + fused_fit) -> full validation & resume!
    comp_dir = tmp_path / "comp_fit"
    report = compress_fused_corpus(fit_manifest, comp_dir, hidden=geom.hidden, fit_stride=1)
    assert report["screened"] is True
    assert report["provenance_files"] == 1
    assert (comp_dir / "provenance").is_dir()

    # Save calibration corpus outside orig_tree before deleting orig_tree (raw + fused_fit).
    cal_keep = tmp_path / "cal_keep"
    shutil.copytree(cal_manifest.parent, cal_keep)
    # Rebind raw_capture in cal_keep to local capture.json so orig_tree/raw can be completely deleted too.
    cal_doc = read_json(cal_keep / "corpus.json")
    for item in sequence(cal_doc["records"]):
        r = record(item)
        mp = resolve_ref(r["metadata"], cal_keep, verify=True)
        md = read_json(mp)
        md["raw_capture"] = file_ref(mp.parent / "capture.json", mp.parent)
        md["token_replay"] = dict(record(md["token_replay"])) | {
            "source_metadata": file_ref(fx["shard_path"], mp.parent)
        }
        atomic_write_bytes(mp, canonical_json(md))
        r["metadata"] = file_ref(mp, cal_keep)
    write_json(cal_keep / "corpus.json", cal_doc)

    # Move compressed fit corpus to a deep unrelated path & DELETE original raw/ + fused_fit/ + fused_cal/!
    moved_dir = tmp_path / "isolated_destination" / "a" / "b" / "moved_screened_fit"
    moved_dir.parent.mkdir(parents=True)
    shutil.move(str(comp_dir), str(moved_dir))
    shutil.rmtree(fx["orig_tree"])
    moved_manifest = moved_dir / "corpus.json"

    # Verify zero paths escape moved_dir and Clearance + ScreenGuard + decode all pass!
    ver = verify_fused_corpus(moved_manifest, shape=geom, slots=4, min_labels=3)
    assert ver["status"] == "verified"
    assert ver["screened"] is True
    assert ver["self_contained"] is True
    assert ver["external_refs"] == 0
    assert ver["provenance_files"] == 1
    assert ver["decoded_records"] == 2
    assert label_frequencies(moved_manifest)

    # Train fresh with separate screened calibration -> move again -> exact resume!
    reset_feature_load_stats()
    whole = run_training(
        _make_train_cfg(
            source=fx["source"],
            baseline=fx["baseline"],
            vocabulary=fx["vocabulary"],
            corpus=moved_manifest,
            output=tmp_path / "screened_whole",
            geometry=geom.to_dict(),
            updates=4,
            checkpoint_every=2,
            calibration=Sample(1, 2, 7),
            calibration_corpus=cal_keep / "corpus.json",
        )
    )
    stats = snapshot_feature_load_stats()
    assert f"{CODEC_DTYPE}:fit" in stats
    assert "fused_float16:fit" not in stats
    assert "fused_float16:calibration" in stats

    moved_again = tmp_path / "second_move" / "screened_fit"
    moved_again.parent.mkdir(parents=True)
    shutil.move(str(moved_dir), str(moved_again))
    ckpt2 = tmp_path / "screened_whole" / "checkpoints" / "step-0000002.pt"
    resumed = run_training(
        _make_train_cfg(
            source=fx["source"],
            baseline=fx["baseline"],
            vocabulary=fx["vocabulary"],
            corpus=moved_again / "corpus.json",
            output=tmp_path / "screened_resumed",
            geometry=geom.to_dict(),
            updates=4,
            mode="resume",
            parent=ckpt2,
            checkpoint_every=2,
            calibration=Sample(1, 2, 7),
            calibration_corpus=cal_keep / "corpus.json",
        )
    )
    assert resumed["last_loss"] == whole["last_loss"]
    assert record(resumed["export"])["sha256"] == record(whole["export"])["sha256"]

    # 3. Post-move tamper detection checks (each on an isolated copy of moved_again):
    def _clone(name: str) -> Path:
        dst = tmp_path / "tamper" / name
        shutil.copytree(moved_again, dst)
        return dst

    # 3a. Corrupt codec-scale.f32 -> caught eagerly by TrainingCorpus AND verify_fused_corpus!
    t_scale = _clone("scale")
    sb = bytearray((t_scale / "codec-scale.f32").read_bytes())
    sb[0] ^= 0xFF
    (t_scale / "codec-scale.f32").write_bytes(bytes(sb))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        TrainingCorpus(t_scale / "corpus.json", shape=geom, min_labels=3, verify=True)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_fused_corpus(t_scale / "corpus.json", shape=geom, min_labels=3)

    # 3b. Corrupt provenance shard -> caught eagerly by Clearance.capture AND verify_fused_corpus!
    t_prov = _clone("prov")
    prov_file = next((t_prov / "provenance").iterdir())
    prov_file.write_bytes(prov_file.read_bytes() + b" ")
    with pytest.raises(ValueError, match="isolation pin mismatch"):
        TrainingCorpus(t_prov / "corpus.json", shape=geom, min_labels=3, verify=True)
    with pytest.raises(ValueError, match="size mismatch|sha256 mismatch"):
        verify_fused_corpus(t_prov / "corpus.json", shape=geom, min_labels=3)

    # 3c. Corrupt capture.json (raw_capture) -> caught eagerly by Clearance.capture AND verify_fused_corpus!
    t_cap = _clone("cap")
    first_meta_p = resolve_ref(
        record(sequence(read_json(t_cap / "corpus.json")["records"])[0])["metadata"],
        t_cap,
        verify=True,
    )
    cap_p = first_meta_p.parent / "capture.json"
    cap_p.write_bytes(cap_p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="isolation pin mismatch"):
        TrainingCorpus(t_cap / "corpus.json", shape=geom, min_labels=3, verify=True)
    with pytest.raises(ValueError, match="size mismatch|sha256 mismatch"):
        verify_fused_corpus(t_cap / "corpus.json", shape=geom, min_labels=3)

    # 3d. Corrupt source.json -> caught eagerly by capture_source AND verify_fused_corpus!
    t_src = _clone("src")
    first_meta_s = resolve_ref(
        record(sequence(read_json(t_src / "corpus.json")["records"])[0])["metadata"],
        t_src,
        verify=True,
    )
    src_p = first_meta_s.parent / "source.json"
    src_p.write_bytes(src_p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="size mismatch|sha256 mismatch"):
        TrainingCorpus(t_src / "corpus.json", shape=geom, min_labels=3, verify=True)

    # 3e. Record scale_sha256 diverges from manifest -> caught eagerly by TrainingCorpus!
    t_mismatch = _clone("scale_mismatch")
    m_doc = read_json(t_mismatch / "corpus.json")
    r0 = record(sequence(m_doc["records"])[0])
    mp0 = resolve_ref(r0["metadata"], t_mismatch, verify=True)
    md0 = read_json(mp0)
    md0["feature_codec"] = dict(record(md0["feature_codec"])) | {"scale_sha256": "f" * 64}
    atomic_write_bytes(mp0, canonical_json(md0))
    r0["metadata"] = file_ref(mp0, t_mismatch)
    write_json(t_mismatch / "corpus.json", m_doc)
    with pytest.raises(ValueError, match="scale_sha256 differs from manifest"):
        TrainingCorpus(t_mismatch / "corpus.json", shape=geom, min_labels=3, verify=True)

    # 3e2. Mixed float16 record inside a feature_codec-tagged manifest -> caught eagerly!
    t_mixed = _clone("mixed_dtype")
    mx_doc = read_json(t_mixed / "corpus.json")
    mx_r0 = record(sequence(mx_doc["records"])[0])
    mx_mp = resolve_ref(mx_r0["metadata"], t_mixed, verify=True)
    mx_md = read_json(mx_mp)
    mx_md["feature_dtype"] = "float16"
    atomic_write_bytes(mx_mp, canonical_json(mx_md))
    mx_r0["metadata"] = file_ref(mx_mp, t_mixed)
    write_json(t_mixed / "corpus.json", mx_doc)
    with pytest.raises(ValueError, match="codec-tagged corpus requires"):
        TrainingCorpus(t_mixed / "corpus.json", shape=geom, min_labels=3, verify=True)

    # 3e3. Corrupt fused.i8g128 payload byte -> caught on load_capture & verify_fused_corpus!
    t_feat = _clone("corrupt_feat")
    f_r0 = record(sequence(read_json(t_feat / "corpus.json")["records"])[0])
    f_bin = resolve_ref(sequence(f_r0["files"])[0], t_feat, verify=True)
    assert f_bin.name == CODEC_FILENAME
    fb = bytearray(f_bin.read_bytes())
    fb[-1] ^= 0xFF
    f_bin.write_bytes(bytes(fb))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_capture(f_r0, t_feat, hidden=geom.hidden, min_labels=3, verify=True)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_fused_corpus(t_feat / "corpus.json", shape=geom, min_labels=3)

    # 3f. Symlink inside portable corpus -> caught by verify_self_contained_layout!
    t_sym = _clone("symlink")
    (t_sym / "escape.txt").symlink_to(tmp_path / "screened_resumed")
    with pytest.raises(ValueError, match="symlink forbidden"):
        verify_self_contained_layout(t_sym / "corpus.json", hidden=geom.hidden)

    # 3g. Escaping relative path in metadata -> caught by verify_self_contained_layout!
    t_esc = _clone("escape")
    e_doc = read_json(t_esc / "corpus.json")
    e_r0 = record(sequence(e_doc["records"])[0])
    e_mp = resolve_ref(e_r0["metadata"], t_esc, verify=True)
    e_md = read_json(e_mp)
    e_md["raw_capture"] = dict(record(e_md["raw_capture"])) | {"path": "../../../outside.json"}
    atomic_write_bytes(e_mp, canonical_json(e_md))
    e_r0["metadata"] = file_ref(e_mp, t_esc)
    write_json(t_esc / "corpus.json", e_doc)
    with pytest.raises(ValueError, match="escapes corpus root"):
        verify_self_contained_layout(t_esc / "corpus.json", hidden=geom.hidden)


def test_mixture_min3_wrapper_non_train_protection_and_cli(tmp_path: Path) -> None:
    geom = tiny_geometry(layers=1)
    inputs_all = make_tiny_inputs(tmp_path / "raw_all", geometry=geom, records=4, seed=11)

    # Split 4 distinct records into 2 components; add a dev record to component A.
    all_raw = read_json(inputs_all.corpus)
    target_sha = string(all_raw["target_sha256"])
    all_rows = [record(r) for r in sequence(all_raw["records"])]
    dev_row = copy.deepcopy(record(sequence(read_json(inputs_all.dev_corpus)["records"])[0]))
    dev_meta = read_json(
        resolve_ref(dev_row["metadata"], inputs_all.dev_corpus.parent, verify=True)
    )
    dev_prompt_hash = prompt_identity(dev_meta)

    comp_a_manifest = write_json(
        tmp_path / "raw_all" / "corpus" / "comp_a.json",
        all_raw | {"records": [*all_rows[:2], dev_row], "expected_train": 2},
    )
    comp_b_manifest = write_json(
        tmp_path / "raw_all" / "corpus" / "comp_b.json",
        all_raw | {"records": all_rows[2:], "expected_train": 2},
    )

    mixture_raw = write_json(
        tmp_path / "raw_mix.json",
        {
            "schema": "corpus-mixture-v1",
            "target_sha256": target_sha,
            "protected": ["heldout24", "extra-protected-id"],
            "components": [
                {"kind": "corpus-v1", "source": file_ref(comp_a_manifest, tmp_path)},
                {"kind": "corpus-v1", "source": file_ref(comp_b_manifest, tmp_path)},
            ],
        },
    )
    fused_mix_dir = tmp_path / "fused_mix"
    fuse_corpus(
        mixture_raw, inputs_all.baseline, fused_mix_dir, dtype="f16", device="cpu", geometry=geom
    )

    # Wrap fused-mixture-v1 inside fused-replay-min3-v1!
    min3_wrapper = write_json(
        fused_mix_dir / "replay-min3.json",
        {
            "schema": "fused-replay-min3-v1",
            "protected": ["wrapper-protected-id"],
            "source": file_ref(fused_mix_dir / "mixture.json", fused_mix_dir),
        },
    )

    # Compress with limit_records=3 (must preserve non-train dev identities & prompt hash in protected!).
    comp_mix_dir = tmp_path / "comp_mix"
    report = compress_fused_corpus(
        min3_wrapper, comp_mix_dir, hidden=geom.hidden, fit_stride=1, limit_records=3
    )
    assert report["train_records"] == 3
    assert report["corpus_schema"] == "fused-replay-min3-v1"

    # Keep model weights, delete ALL original raw + fused inputs, and move compressed mixture!
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    src_g = models_dir / "source.gguf"
    base_g = models_dir / "baseline.gguf"
    vocab_g = models_dir / "vocab.gguf"
    shutil.copy2(inputs_all.source, src_g)
    shutil.copy2(inputs_all.baseline, base_g)
    shutil.copy2(inputs_all.vocabulary, vocab_g)

    moved_mix = tmp_path / "moved_mix_root" / "nested" / "corpus"
    moved_mix.parent.mkdir(parents=True)
    shutil.move(str(comp_mix_dir), str(moved_mix))
    for old in (tmp_path / "raw_all", fused_mix_dir, tmp_path / "raw_mix.json"):
        if old.is_dir():
            shutil.rmtree(old)
        elif old.exists():
            old.unlink()

    moved_min3 = moved_mix / "replay-min3.json"
    moved_mixture = moved_mix / "mixture.json"
    prot_set = set(string(v) for v in sequence(read_json(moved_mixture)["protected"]))
    assert "extra-protected-id" in prot_set
    assert "wrapper-protected-id" in prot_set
    assert dev_prompt_hash in prot_set
    assert record_names(dev_row) <= prot_set

    ver = verify_fused_corpus(moved_min3, shape=geom, slots=4, min_labels=15)
    assert ver["status"] == "verified"
    assert ver["corpus_schema"] == "fused-replay-min3-v1"
    assert ver["records"] == 3
    assert ver["decoded_records"] == 3
    assert ver["external_refs"] == 0
    assert label_frequencies(moved_mixture)

    # Exact resume across another move on fused-replay-min3-v1 mixture!
    whole = run_training(
        _make_train_cfg(
            source=src_g,
            baseline=base_g,
            vocabulary=vocab_g,
            corpus=moved_min3,
            output=tmp_path / "mix_whole",
            geometry=geom.to_dict(),
            updates=4,
            checkpoint_every=2,
        )
    )
    moved_mix_2 = tmp_path / "moved_mix_2"
    shutil.move(str(moved_mix), str(moved_mix_2))
    resumed = run_training(
        _make_train_cfg(
            source=src_g,
            baseline=base_g,
            vocabulary=vocab_g,
            corpus=moved_mix_2 / "replay-min3.json",
            output=tmp_path / "mix_resumed",
            geometry=geom.to_dict(),
            updates=4,
            mode="resume",
            parent=tmp_path / "mix_whole" / "checkpoints" / "step-0000002.pt",
            checkpoint_every=2,
        )
    )
    assert resumed["last_loss"] == whole["last_loss"]
    assert record(resumed["export"])["sha256"] == record(whole["export"])["sha256"]
    # Mixture component codec scale mismatch fails closed eagerly in TrainingCorpus!
    bad_mix_dir = tmp_path / "bad_mix_mismatch"
    shutil.copytree(moved_mix_2, bad_mix_dir)
    c0_path = bad_mix_dir / "component-0" / "corpus.json"
    c0_doc = read_json(c0_path)
    c0_doc["feature_codec"] = dict(record(c0_doc["feature_codec"])) | {"scale_sha256": "e" * 64}
    c0_doc["feature_codec"] = {
        k: v for k, v in record(c0_doc["feature_codec"]).items() if k != "scale_file"
    }
    atomic_write_bytes(c0_path, canonical_json(c0_doc))
    mix_doc = read_json(bad_mix_dir / "mixture.json")
    comps = [dict(record(c)) for c in sequence(mix_doc["components"])]
    comps[0]["source"] = file_ref(c0_path, bad_mix_dir)
    mix_doc["components"] = comps
    write_json(bad_mix_dir / "mixture.json", mix_doc)
    with pytest.raises(ValueError, match="component feature_codec differs from mixture"):
        TrainingCorpus(bad_mix_dir / "mixture.json", shape=geom, min_labels=3, verify=True)


def test_cli_compress_and_verify_fused_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "raw", geometry=geom, records=2)
    fused_dir = tmp_path / "fused"
    fuse_corpus(inputs.corpus, inputs.baseline, fused_dir, dtype="f16", device="cpu", geometry=geom)

    # Patch Geometry default hidden for CLI verify/compress on tiny geometry.
    monkeypatch.setattr(
        "bitdraft.cli.compress_fused_corpus",
        lambda corpus, output, **kw: compress_fused_corpus(
            corpus, output, hidden=geom.hidden, **kw
        ),
    )
    monkeypatch.setattr(
        "bitdraft.cli.verify_fused_corpus",
        lambda corpus, **kw: verify_fused_corpus(corpus, shape=geom, **kw),
    )
    comp_dir = tmp_path / "cli_comp"
    assert (
        cli_main(
            ["compress-fused", str(fused_dir / "corpus.json"), str(comp_dir), "--threads", "1"]
        )
        == 0
    )
    shutil.rmtree(tmp_path / "raw")
    shutil.rmtree(fused_dir)
    moved = tmp_path / "cli_moved"
    shutil.move(str(comp_dir), str(moved))
    assert (
        cli_main(
            ["verify-fused", str(moved / "corpus.json"), "--min-labels", "3", "--threads", "1"]
        )
        == 0
    )


def test_streaming_writer_and_scale_accumulator_bit_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    tokens, hidden = 95, 256
    x = rng.normal(0.0, 3.0, size=(tokens, hidden)).astype(np.float32)
    x[:, [0, 17, 130]] *= 15.0
    x[0, :] = 0.0
    x[1, :] = 65504.0
    x_f16 = np.ascontiguousarray(x.astype(np.float16), dtype=np.dtype("<f2"))

    # ChannelScaleAccumulator must be bit-identical across arbitrary unaligned chunk sizes.
    f16_path = tmp_path / "sample.f16"
    f16_path.write_bytes(x_f16.tobytes())
    acc_ref = ChannelScaleAccumulator(hidden=hidden, stride=4)
    acc_ref.add_f16_file(f16_path, tokens)
    ref_scale, ref_summary = acc_ref.finalize(
        fit_corpus_sha256="a" * 64,
        target_sha256="b" * 64,
        fusion_sha256="c" * 64,
    )
    for chunk_size in (1, 7, 13, 64, 95):
        acc = ChannelScaleAccumulator(hidden=hidden, stride=4)
        acc.begin_record()
        for start in range(0, tokens, chunk_size):
            acc.update_chunk(x_f16[start : start + chunk_size])
        acc.end_record()
        got_scale, got_summary = acc.finalize(
            fit_corpus_sha256="a" * 64,
            target_sha256="b" * 64,
            fusion_sha256="c" * 64,
        )
        assert got_scale.tobytes() == ref_scale.tobytes()
        assert got_summary["scale_sha256"] == ref_summary["scale_sha256"]

    # StreamingFusedInt8Writer must match encode_fused_int8_g128 byte-for-byte for any chunk size.
    expected_payload = encode_fused_int8_g128(x_f16, ref_scale)
    for chunk_size in (1, 7, 13, 64, 95):
        out_path = tmp_path / f"stream_{chunk_size}.i8g128"
        writer = StreamingFusedInt8Writer(
            out_path, tokens=tokens, hidden=hidden, ch_scale=ref_scale
        )
        for start in range(0, tokens, chunk_size):
            writer.write_chunk(x_f16[start : start + chunk_size])
        stats = writer.finalize()
        assert out_path.read_bytes() == expected_payload
        assert int(stats["encoded_bytes"]) == len(expected_payload)

    # Aborted writer leaves zero partial/temp files behind.
    abort_dir = tmp_path / "abort_check"
    abort_target = abort_dir / CODEC_FILENAME
    w_abort = StreamingFusedInt8Writer(
        abort_target, tokens=tokens, hidden=hidden, ch_scale=ref_scale
    )
    w_abort.write_chunk(x_f16[:10])
    w_abort.abort()
    assert not abort_target.exists()
    assert list(abort_dir.glob(".tmp-*")) == []

    # load_channel_scales must enforce target_sha256 and fusion_sha256 when recorded.
    scale_dir = tmp_path / "scale_pin"
    scale_dir.mkdir()
    scale_bin = scale_dir / "codec-scale.f32"
    scale_bin.write_bytes(ref_scale.tobytes())
    scale_json = write_json(
        scale_dir / "codec-scale.json",
        ref_summary | {"scale_file": file_ref(scale_bin, scale_dir)},
    )
    loaded, _ = load_channel_scales(
        scale_json,
        hidden=hidden,
        verify=True,
        expected_target_sha256="b" * 64,
        expected_fusion_sha256="c" * 64,
    )
    assert loaded.tobytes() == ref_scale.tobytes()
    with pytest.raises(ValueError, match="target_sha256 differs"):
        load_channel_scales(
            scale_json,
            hidden=hidden,
            verify=True,
            expected_target_sha256="f" * 64,
            expected_fusion_sha256="c" * 64,
        )
    with pytest.raises(ValueError, match="fusion_sha256 differs"):
        load_channel_scales(
            scale_json,
            hidden=hidden,
            verify=True,
            expected_target_sha256="b" * 64,
            expected_fusion_sha256="f" * 64,
        )


def _setup_screened_13_raw_and_stream_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fit_records: int = 5
) -> dict[str, object]:
    geom = tiny_geometry(layers=1)
    total_records = fit_records + 1
    raw_inputs = make_tiny_inputs(
        tmp_path / "base_inputs",
        geometry=geom,
        records=total_records,
        seed=37,
        feature_dtype="float16",
    )
    iso_dir = tmp_path / "iso_anchor"
    iso_dir.mkdir()
    snapshot = iso_dir / "snapshot.jsonl"
    vocab = [chr(97 + (i % 26)) + str(i) for i in range(64)]
    docs = [
        dict(role="policy", row=dict(vocab=vocab, excluded=["hidden-alias"], suite=["suite-key"]))
    ]
    snapshot.write_bytes(b"".join(canonical_json(r) for r in docs))
    monkeypatch.setattr(isolation, "CURRENT", iso_dir / "active.json")
    monkeypatch.setattr(isolation, "SNAPSHOT", sha256_file(snapshot))

    raw_corpus = read_json(raw_inputs.corpus)
    raw_rows = [record(r) for r in sequence(raw_corpus["records"])]
    cal_idx = total_records - 1

    prompt_hashes: list[str] = []
    metas: list[Record] = []
    for row in raw_rows:
        m = read_json(resolve_ref(row["metadata"], raw_inputs.corpus.parent, verify=True))
        metas.append(m)
        prompt_hashes.append(prompt_identity(m))

    fit_protected = sorted(
        {
            "heldout24",
            "hidden-alias",
            prompt_hashes[cal_idx],
            *record_names(raw_rows[cal_idx]),
            f"alias-{cal_idx}",
            f"key-{cal_idx}",
        }
    )
    cal_protected_set: set[str] = {"heldout24", "hidden-alias"}
    for idx in range(fit_records):
        cal_protected_set.add(prompt_hashes[idx])
        cal_protected_set.update(record_names(raw_rows[idx]))
        cal_protected_set.add(f"alias-{idx}")
        cal_protected_set.add(f"key-{idx}")
    cal_protected = sorted(cal_protected_set)

    bank_rows: list[Record] = []
    for idx, (row, meta, phash) in enumerate(zip(raw_rows, metas, prompt_hashes, strict=True)):
        purpose = "calibration" if idx == cal_idx else "fit"
        prot = cal_protected if purpose == "calibration" else fit_protected
        base_bank: Record = dict(
            id=row["id"],
            role="train",
            group=row["group"],
            aliases=[f"alias-{idx}"],
            source="synthetic",
            source_key=f"key-{idx}",
            ancestry="verified",
            category=row["topic"],
            topic=row["topic"],
            token_sha256=phash,
            input_tokens=integer(meta["prompt_tokens"]),
            template_sha256="c" * 64,
            thinking=False,
            messages=[dict(role="user", content=f"unique screened streaming prompt {idx}")],
        )
        bank_rows.append(screen_row(base_bank, isolation.TARGET, canonical_identity(prot), purpose))

    bank_path = iso_dir / "bank.jsonl"
    bank_path.write_bytes(b"".join(canonical_json(r) for r in bank_rows))

    writer_dir = iso_dir / "writer"
    shards_dir = writer_dir / "shards"
    shards_dir.mkdir(parents=True)
    writer_spec = write_json(
        writer_dir / "specification.json",
        dict(schema="token-writer-v1", target_sha256=isolation.TARGET, seed=8101),
    )

    def _build_shard(shard_path: Path, indices: list[int], prot: list[str]) -> list[Record]:
        shard_records: list[Record] = []
        shard_prov: Record = {}
        for idx in indices:
            brow = bank_rows[idx]
            meta = metas[idx]
            # Writer token-stream-v1 omits the terminal EOG token; EOG is predicted at the last position.
            raw_toks = [integer(v) for v in sequence(meta["input_tokens"])]
            eog_set = {integer(v) for v in sequence(meta["eog_ids"])}
            toks = raw_toks[:-1] if raw_toks and raw_toks[-1] in eog_set else raw_toks
            ptoks = integer(meta["prompt_tokens"])
            sc = record(brow["screen"])
            source_row: Record = {
                "bank_row_sha256": canonical_identity(brow),
                "input_tokens": ptoks,
                "screen_sha256": canonical_identity(sc),
                "template_sha256": brow["template_sha256"],
                "thinking": False,
                "token_sha256": brow["token_sha256"],
            }
            stream_obj: Record = {
                "schema": "token-stream-v1",
                "id": brow["id"],
                "target_sha256": isolation.TARGET,
                "template_sha256": brow["template_sha256"],
                "thinking": False,
                "tokens": toks,
                "tokens_sha256": canonical_identity({"tokens": toks}),
                "prompt_tokens": ptoks,
                "supervised_spans": [[ptoks - 1, len(toks) - 1]],
                "origin": {
                    "route": "bank-writing-v1",
                    "stop_type": "eos",
                    "output_cap": len(toks) - ptoks,
                    "truncated": False,
                    "temperature": 0.0,
                },
            }
            shard_records.append(
                {
                    "id": brow["id"],
                    "role": "train",
                    "group": brow["group"],
                    "topic": brow["topic"],
                    "source": brow["source"],
                    "aliases": stream_aliases(brow),
                    "ancestry": "verified",
                    "prior_use": "unknown",
                    "screen": sc,
                    "source_row": source_row,
                    "stream": stream_obj,
                }
            )
            shard_prov[string(brow["id"])] = provenance(brow)
        payload = canonical_json(
            {
                "schema": "token-stream-bank-v1",
                "target_sha256": isolation.TARGET,
                "protected": prot,
                "skipped": [],
                "provenance": shard_prov,
                "records": shard_records,
            }
        )
        publish_shard(
            shard_path,
            payload,
            shard_binding(read_json(writer_spec), [string(r["id"]) for r in shard_records]),
        )
        return shard_records

    fit_shard_path = shards_dir / "streams-fit.json"
    cal_shard_path = shards_dir / "streams-cal.json"
    fit_shard_records = _build_shard(fit_shard_path, list(range(fit_records)), fit_protected)
    cal_shard_records = _build_shard(cal_shard_path, [cal_idx], cal_protected)

    spec_path = write_json(
        iso_dir / "spec.json",
        dict(
            schema=isolation.POLICY,
            snapshot=file_ref(snapshot, iso_dir),
            banks=[file_ref(bank_path, iso_dir)],
            workloads=[],
            dev=[],
            streams=[file_ref(fit_shard_path, iso_dir), file_ref(cal_shard_path, iso_dir)],
        ),
    )
    audit_res = isolation.audit(spec_path, iso_dir / "first")
    assert audit_res["groups"] == 0
    review_path = write_json(
        iso_dir / "review.json",
        dict(
            reviewer="pytest",
            report_sha256=audit_res["report"],
            semantic_review="clear",
            false_positives={},
        ),
    )
    assert (
        isolation.audit(spec_path, iso_dir / "second", review_path, activate=True)["status"]
        == "active"
    )

    # Also build screened raw 8-tap corpus-v1 manifests (fit + calibration) for direct fuse_corpus tests.
    raw_tree = tmp_path / "screened_raw"
    raw_fit_dir = raw_tree / "fit"
    raw_cal_dir = raw_tree / "cal"
    raw_fit_dir.mkdir(parents=True)
    raw_cal_dir.mkdir(parents=True)

    def _materialize_raw_corpus(
        dest_dir: Path, indices: list[int], s_records: list[Record], shard_p: Path, prot: list[str]
    ) -> Path:
        entries: list[Record] = []
        for idx, srec in zip(indices, s_records, strict=True):
            rec_id = string(srec["id"])
            orig_row = raw_rows[idx]
            orig_meta = metas[idx]
            cell = dest_dir / rec_id
            cell.mkdir(parents=True)
            toks = [integer(v) for v in sequence(record(srec["stream"])["tokens"])]
            ptoks = integer(orig_meta["prompt_tokens"])
            cell_files: list[Record] = []
            for fref in sequence(orig_row["files"]):
                src_p = resolve_ref(fref, raw_inputs.corpus.parent, verify=True)
                dst_p = cell / src_p.name
                raw_bytes = src_p.read_bytes()
                dst_p.write_bytes(raw_bytes[: len(toks) * geom.hidden * 2])
                cell_files.append(file_ref(dst_p, dest_dir))
            positions = list(range(ptoks - 1, len(toks)))
            greedy = toks[ptoks:] + [integer(sequence(orig_meta["eog_ids"])[0])]
            cap_doc: Record = {
                "input_tokens": toks,
                "prompt_tokens": ptoks,
                "logit_positions": positions,
                "greedy_ids": greedy,
                "eog_ids": orig_meta["eog_ids"],
                "taps": list(TAPS),
                "feature_semantics": orig_meta["feature_semantics"],
                "feature_dtype": "float16",
                "supervised_spans": [[ptoks - 1, len(toks) - 1]],
                "replay": {"chunk": 32},
            }
            cap_p = atomic_write_bytes(cell / "capture.json", canonical_json(cap_doc))
            src_p_out = atomic_write_bytes(cell / "source.json", canonical_json(srec["source_row"]))
            ts_p = atomic_write_bytes(
                cell / "token-stream.json",
                canonical_json(
                    token_stream(
                        rec_id,
                        tuple(toks),
                        ((ptoks - 1, len(toks) - 1),),
                        ptoks,
                        isolation.TARGET,
                        record(srec["source_row"]),
                        {
                            "route": "token-replay-v1",
                            "chunk": 32,
                            "source_metadata": file_ref(shard_p, cell),
                        },
                    )
                ),
            )
            cell_files.extend(
                [
                    file_ref(cap_p, dest_dir),
                    file_ref(src_p_out, dest_dir),
                    file_ref(ts_p, dest_dir),
                ]
            )
            meta_doc = cap_doc | {
                "window_policy": "full15",
                "target_sha256": isolation.TARGET,
                "screen_sha256": canonical_identity(srec["screen"]),
                "raw_capture": file_ref(cap_p, cell),
                "token_replay": {
                    "source_metadata": file_ref(shard_p, cell),
                    "tokens_sha256": record(srec["stream"])["tokens_sha256"],
                },
            }
            meta_p = atomic_write_bytes(cell / "training-metadata.json", canonical_json(meta_doc))
            entries.append(
                {
                    "id": rec_id,
                    "source": srec["source"],
                    "group": srec["group"],
                    "topic": srec["topic"],
                    "aliases": srec["aliases"],
                    "role": "train",
                    "ancestry": "verified",
                    "prior_use": "unknown",
                    "screen": srec["screen"],
                    "metadata": file_ref(meta_p, dest_dir),
                    "files": cell_files,
                }
            )
        return write_json(
            dest_dir / "corpus.json",
            {
                "schema": 1,
                "target_sha256": isolation.TARGET,
                "protected": prot,
                "expected_train": len(entries),
                "records": entries,
            },
        )

    raw_fit_manifest = _materialize_raw_corpus(
        raw_fit_dir, list(range(fit_records)), fit_shard_records, fit_shard_path, fit_protected
    )
    raw_cal_manifest = _materialize_raw_corpus(
        raw_cal_dir, [cal_idx], cal_shard_records, cal_shard_path, cal_protected
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    src_g = models_dir / "source.gguf"
    base_g = models_dir / "baseline.gguf"
    vocab_g = models_dir / "vocab.gguf"
    shutil.copy2(raw_inputs.source, src_g)
    shutil.copy2(raw_inputs.baseline, base_g)
    shutil.copy2(raw_inputs.vocabulary, vocab_g)

    return {
        "geom": geom,
        "source": src_g,
        "baseline": base_g,
        "vocabulary": vocab_g,
        "raw_tree": raw_tree,
        "raw_fit_manifest": raw_fit_manifest,
        "raw_cal_manifest": raw_cal_manifest,
        "fit_shard": fit_shard_path,
        "cal_shard": cal_shard_path,
        "fit_ids": [string(r["id"]) for r in fit_shard_records],
        "cal_ids": [string(r["id"]) for r in cal_shard_records],
        "iso_dir": iso_dir,
    }


def _write_fake_capture_helper(path: Path, hidden: int, control_path: Path, log_path: Path) -> Path:
    path.write_text(
        "\n".join(
            [
                "#!/usr/bin/env python3",
                "import json, struct, sys",
                "from pathlib import Path",
                "TAPS = (2, 6, 10, 14, 18, 22, 26, 30)",
                f"HIDDEN = {hidden}",
                f"CONTROL = Path({str(control_path)!r})",
                f"LOG = Path({str(log_path)!r})",
                "print(json.dumps({'ready': True}), flush=True)",
                "for raw in sys.stdin:",
                "    if not raw.strip(): continue",
                "    req = json.loads(raw)",
                "    out = Path(req['output'])",
                "    rec_id = out.name",
                "    attempt_dir = out.parent",
                "    root_dir = attempt_dir.parent",
                "    live_raw = [",
                "        str(p.relative_to(root_dir))",
                "        for a in sorted(root_dir.glob('attempt-*'))",
                "        if a.is_dir()",
                "        for p in sorted(a.iterdir())",
                "        if p.is_dir()",
                "    ]",
                "    f16_files = [str(p.relative_to(root_dir)) for p in sorted(root_dir.rglob('fused.f16'))]",
                "    with LOG.open('a', encoding='utf-8') as lf:",
                "        lf.write(json.dumps({'rec_id': rec_id, 'live_raw_before': live_raw, 'f16_before': f16_files}) + '\\n')",
                "    out.mkdir(parents=True, exist_ok=True)",
                "    tokens = [int(t) for t in req['tokens']]",
                "    spans = req['spans']",
                "    positions = [p for a, b in spans for p in range(int(a), int(b) + 1)]",
                "    greedy = [tokens[p + 1] if p + 1 < len(tokens) else 62 for p in positions]",
                "    ctrl = json.loads(CONTROL.read_text(encoding='utf-8')) if CONTROL.is_file() else {}",
                "    if ctrl.get('fail_on') == rec_id:",
                "        (out / 'layer-2.f16').write_bytes(b'partial-orphan-raw')",
                "        sys.exit(9)",
                "    rec_seed = sum((i + 1) * ord(ch) for i, ch in enumerate(rec_id))",
                "    for idx, tap in enumerate(TAPS):",
                "        vals = [",
                "            (((t * 3 + idx * 5 + c + rec_seed) % 23) - 11) * (1.25 if c in (0, 7, 130) else 0.125)",
                "            for t in range(len(tokens))",
                "            for c in range(HIDDEN)",
                "        ]",
                "        (out / f'layer-{tap}.f16').write_bytes(struct.pack(f'<{len(vals)}e', *vals))",
                "    meta = {",
                "        'input_tokens': tokens, 'prompt_tokens': int(spans[0][0]) + 1,",
                "        'logit_positions': positions, 'greedy_ids': greedy, 'eog_ids': [62],",
                "        'taps': list(TAPS), 'feature_semantics': 'zero_based_pre_block_input_all_tokens',",
                "        'feature_dtype': 'float16', 'supervised_spans': spans, 'replay': req['replay'],",
                "    }",
                "    (out / 'capture.json').write_text(json.dumps(meta), encoding='utf-8')",
                "    print(json.dumps({'status': 'complete', 'output': str(out)}), flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    path.chmod(0o700)
    return path


def test_direct_fuse_corpus_int8_zero_f16_parity_isolation_and_portability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _setup_screened_13_raw_and_stream_fixture(tmp_path, monkeypatch, fit_records=3)
    geom = fx["geom"]
    assert isinstance(geom, type(tiny_geometry(layers=1)))
    base_g = Path(str(fx["baseline"]))
    raw_fit = Path(str(fx["raw_fit_manifest"]))
    raw_cal = Path(str(fx["raw_cal_manifest"]))

    # Baseline f16 rejects codec scale options fail-closed, and STILL accepts screened calibration!
    with pytest.raises(ValueError, match="codec scale options require"):
        fuse_corpus(
            raw_fit,
            base_g,
            tmp_path / "bad_f16_opt",
            dtype="f16",
            device="cpu",
            geometry=geom,
            scale_bootstrap_records=2,
        )
    cal_f16_dir = tmp_path / "cal_f16_baseline"
    cal_f16_res = fuse_corpus(
        raw_cal, base_g, cal_f16_dir, dtype="f16", device="cpu", geometry=geom
    )
    assert cal_f16_res["fused_dtype"] == "float16"

    # Two-step reference: fuse(f16) -> compress_fused_corpus
    two_f16_dir = tmp_path / "two_step_f16"
    fuse_corpus(raw_fit, base_g, two_f16_dir, dtype="f16", rows=7, device="cpu", geometry=geom)
    two_i8_dir = tmp_path / "two_step_i8"
    two_rep = compress_fused_corpus(
        two_f16_dir / "corpus.json", two_i8_dir, hidden=geom.hidden, fit_stride=4
    )

    # Direct opt-in int8 fusion (zero fused.f16 ever written!) must match two-step byte-for-byte.
    direct_dir = tmp_path / "direct_i8"
    direct_res = fuse_corpus(
        raw_fit,
        base_g,
        direct_dir,
        dtype=CODEC_DTYPE,
        rows=7,
        device="cpu",
        geometry=geom,
        fit_stride=4,
    )
    assert direct_res["fused_dtype"] == CODEC_DTYPE
    assert direct_res["f16_scratch_bytes"] == 0
    assert direct_res["screened"] is True
    assert list(direct_dir.rglob("fused.f16")) == []
    assert (direct_dir / "codec-scale.f32").read_bytes() == (
        two_i8_dir / "codec-scale.f32"
    ).read_bytes()
    assert record(direct_res["feature_codec"])["scale_sha256"] == two_rep["scale_sha256"]

    direct_doc = read_json(direct_dir / "corpus.json")
    two_doc = read_json(two_i8_dir / "corpus.json")
    for d_row, t_row in zip(
        sequence(direct_doc["records"]), sequence(two_doc["records"]), strict=True
    ):
        d_feat = resolve_ref(sequence(record(d_row)["files"])[0], direct_dir, verify=True)
        t_feat = resolve_ref(sequence(record(t_row)["files"])[0], two_i8_dir, verify=True)
        assert d_feat.name == CODEC_FILENAME
        assert d_feat.read_bytes() == t_feat.read_bytes()

    # Calibration raw corpus MUST be refused by direct int8 fusion (with AND without scale_file)!
    with pytest.raises(ValueError, match="screen"):
        fuse_corpus(
            raw_cal,
            base_g,
            tmp_path / "cal_i8_denied_1",
            dtype=CODEC_DTYPE,
            device="cpu",
            geometry=geom,
        )
    with pytest.raises(ValueError, match="screen"):
        fuse_corpus(
            raw_cal,
            base_g,
            tmp_path / "cal_i8_denied_2",
            dtype=CODEC_DTYPE,
            device="cpu",
            geometry=geom,
            scale_file=direct_dir / "codec-scale.json",
        )

    # Also test --scale-file mode on raw_fit and verify bit-identity & portability after move/delete.
    sf_dir = tmp_path / "direct_i8_scale_file"
    sf_res = fuse_corpus(
        raw_fit,
        base_g,
        sf_dir,
        dtype="i8g128",
        rows=11,
        device="cpu",
        geometry=geom,
        scale_file=direct_dir / "codec-scale.json",
    )
    assert sf_res["scale_mode"] == "scale_file"
    assert list(sf_dir.rglob("fused.f16")) == []

    # Move direct_dir & delete ALL original raw captures + two_step dirs -> verify_fused_corpus passes!
    moved_dir = tmp_path / "relocated" / "deep" / "direct_i8_portable"
    moved_dir.parent.mkdir(parents=True)
    shutil.move(str(direct_dir), str(moved_dir))
    shutil.rmtree(Path(str(fx["raw_tree"])))
    shutil.rmtree(two_f16_dir)
    shutil.rmtree(two_i8_dir)

    ver = verify_fused_corpus(moved_dir / "corpus.json", shape=geom, slots=4, min_labels=3)
    assert ver["status"] == "verified"
    assert ver["screened"] is True
    assert ver["self_contained"] is True
    assert ver["external_refs"] == 0
    assert ver["decoded_records"] == 3

    # Also verify corpus-mixture-v1 direct int8 fusion preserves non-train protection and zero f16!
    unscreened_in = make_tiny_inputs(
        tmp_path / "mix_raw", geometry=geom, records=4, seed=55, feature_dtype="float16"
    )
    raw_all = read_json(unscreened_in.corpus)
    raw_all_rows = [record(r) for r in sequence(raw_all["records"])]
    dev_row = copy.deepcopy(record(sequence(read_json(unscreened_in.dev_corpus)["records"])[0]))
    dev_prompt_hash = prompt_identity(
        read_json(resolve_ref(dev_row["metadata"], unscreened_in.dev_corpus.parent, verify=True))
    )
    c0 = write_json(
        tmp_path / "mix_raw" / "corpus" / "c0.json",
        raw_all | {"records": [*raw_all_rows[:2], dev_row], "expected_train": 2},
    )
    c1 = write_json(
        tmp_path / "mix_raw" / "corpus" / "c1.json",
        raw_all | {"records": raw_all_rows[2:], "expected_train": 2},
    )
    mix_manifest = write_json(
        tmp_path / "mix_raw" / "mix.json",
        {
            "schema": "corpus-mixture-v1",
            "target_sha256": raw_all["target_sha256"],
            "protected": ["heldout24", "mix-extra-prot"],
            "components": [
                {"kind": "corpus-v1", "source": file_ref(c0, tmp_path / "mix_raw")},
                {"kind": "corpus-v1", "source": file_ref(c1, tmp_path / "mix_raw")},
            ],
        },
    )
    mix_i8_dir = tmp_path / "direct_mix_i8"
    mix_res = fuse_corpus(
        mix_manifest,
        unscreened_in.baseline,
        mix_i8_dir,
        dtype=CODEC_DTYPE,
        rows=8,
        device="cpu",
        geometry=geom,
        scale_bootstrap_records=2,
        fit_stride=1,
    )
    assert mix_res["corpus_format"] == "fused-mixture-v1"
    assert mix_res["bootstrap_records"] == 2
    assert list(mix_i8_dir.rglob("fused.f16")) == []
    shutil.rmtree(tmp_path / "mix_raw")
    mix_ver = verify_fused_corpus(mix_i8_dir / "mixture.json", shape=geom, slots=4, min_labels=3)
    assert mix_ver["status"] == "verified"
    assert mix_ver["external_refs"] == 0
    assert mix_ver["decoded_records"] == 4
    mix_prot = set(string(v) for v in sequence(read_json(mix_i8_dir / "mixture.json")["protected"]))
    assert "mix-extra-prot" in mix_prot
    assert dev_prompt_hash in mix_prot


def test_streaming_replay_and_fuse_int8_bounded_scratch_resume_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _setup_screened_13_raw_and_stream_fixture(tmp_path, monkeypatch, fit_records=5)
    geom = fx["geom"]
    assert isinstance(geom, type(tiny_geometry(layers=1)))
    src_g = Path(str(fx["source"]))
    base_g = Path(str(fx["baseline"]))
    vocab_g = Path(str(fx["vocabulary"]))
    fit_shard = Path(str(fx["fit_shard"]))
    cal_shard = Path(str(fx["cal_shard"]))
    fit_ids = [str(v) for v in sequence(fx["fit_ids"])]
    cal_ids = [str(v) for v in sequence(fx["cal_ids"])]

    target_bin = tmp_path / "target.gguf"
    target_bin.write_bytes(b"synthetic-1.3-target-bytes")
    # Pin isolation.TARGET to match this test's synthetic target_bin hash? No: isolation fixture already
    # cleared isolation.TARGET! Point target_sha check by patching target file? Better: write a file whose
    # sha256 matches? Impossible! Instead patch sha256_file for target_bin OR test unscreened + screened cleanly!
    # Wait: in _setup_screened_13_raw_and_stream_fixture, shard target_sha256 == isolation.TARGET.
    # Patch replay.sha256_file ONLY for target_bin so real isolation.TARGET clearance runs end-to-end!
    real_sha256_file = sha256_file

    def _patched_sha256_file(p: Path) -> str:
        if p.resolve() == target_bin.resolve():
            return isolation.TARGET
        return real_sha256_file(p)

    monkeypatch.setattr("bitdraft.data.replay.sha256_file", _patched_sha256_file)
    monkeypatch.setattr("bitdraft.io.sha256_file", _patched_sha256_file)

    control_path = tmp_path / "capture-control.json"
    log_path = tmp_path / "capture-log.jsonl"
    fake_capture = _write_fake_capture_helper(
        tmp_path / "fake-capture", geom.hidden, control_path, log_path
    )

    def _make_replay_spec(
        spec_name: str, shard: Path, ids: list[str], *, limit_bytes: int = 64 * 1024 * 1024
    ) -> Path:
        return write_json(
            tmp_path / spec_name,
            {
                "schema": "token-replay-v1",
                "binary": file_ref(fake_capture, tmp_path),
                "target": {
                    "path": target_bin.name,
                    "sha256": isolation.TARGET,
                    "bytes": target_bin.stat().st_size,
                },
                "streams": [file_ref(shard, tmp_path)],
                "ids": ids,
                "feature_dtype": "float16",
                "context": 1024,
                "chunk": 32,
                "capture_limit_bytes": limit_bytes,
                "strict_greedy": True,
            },
        )

    fit_spec = _make_replay_spec("fit-replay.json", fit_shard, fit_ids)
    cal_spec = _make_replay_spec("cal-replay.json", cal_shard, cal_ids)

    # 1. Unchanged baseline replay-fuse(f16) works on BOTH fit and calibration shards!
    cal_f16_dir = tmp_path / "rf_cal_f16"
    cal_f16_res = replay_and_fuse(
        cal_spec, base_g, cal_f16_dir, dtype="f16", rows=8, device="cpu", geometry=geom
    )
    assert cal_f16_res["status"] == "complete"
    assert cal_f16_res["fused_dtype"] == "float16"

    # Calibration shard MUST be refused by opt-in int8 replay-fuse BEFORE launching capture!
    log_path.unlink(missing_ok=True)
    with pytest.raises(ValueError, match="screen"):
        replay_and_fuse(
            cal_spec,
            base_g,
            tmp_path / "rf_cal_i8_denied",
            dtype=CODEC_DTYPE,
            rows=8,
            device="cpu",
            geometry=geom,
            scale_bootstrap_records=1,
        )
    assert not log_path.exists()

    # Baseline f16 on fit shard (reference for exact two-step comparison).
    base_f16_dir = tmp_path / "rf_fit_f16"
    base_f16_res = replay_and_fuse(
        fit_spec, base_g, base_f16_dir, dtype="f16", rows=8, device="cpu", geometry=geom
    )
    assert base_f16_res["fused_dtype"] == "float16"

    # Build two-step compressed reference fitted on the first 2 records (matching bootstrap=2).
    f16_doc = read_json(base_f16_dir / "corpus.json")
    sub2_manifest = write_json(
        base_f16_dir / "sub2.json",
        f16_doc | {"records": list(sequence(f16_doc["records"])[:2]), "expected_train": 2},
    )
    two_step_boot2_dir = tmp_path / "two_step_boot2_i8"
    two_step_rep = compress_fused_corpus(
        base_f16_dir / "corpus.json",
        two_step_boot2_dir,
        scale_source=sub2_manifest,
        hidden=geom.hidden,
        fit_stride=4,
    )

    # 2. Mode 2: Cold-start bounded-scratch bootstrap (bootstrap_records=2 across 5 records).
    log_path.unlink(missing_ok=True)
    boot_dir = tmp_path / "rf_fit_i8_boot"
    boot_res = replay_and_fuse(
        fit_spec,
        base_g,
        boot_dir,
        dtype=CODEC_DTYPE,
        rows=7,
        device="cpu",
        geometry=geom,
        discard_raw=True,
        scale_bootstrap_records=2,
        scale_bootstrap_bytes=1024 * 1024,
        fit_stride=4,
    )
    assert boot_res["status"] == "complete"
    assert boot_res["fused_dtype"] == CODEC_DTYPE
    assert boot_res["scale_mode"] == "bootstrap"
    assert boot_res["bootstrap_records"] == 2
    assert boot_res["screened"] is True
    assert not (boot_dir / "scratch").exists()
    assert list(boot_dir.rglob("fused.f16")) == []

    # Verify runtime capture log witnesses: strictly 0 live raw dirs before each request (single-record peak),
    # and strictly <= 2 f16 scratch files during bootstrap, 0 f16 files during Phase 2 streaming!
    log_events = [
        record(read_json_line)
        for read_json_line in (
            __import__("json").loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    ]
    assert [string(ev["rec_id"]) for ev in log_events] == fit_ids
    for idx, ev in enumerate(log_events):
        assert sequence(ev["live_raw_before"]) == []
        f16_live = sequence(ev["f16_before"])
        if idx < 2:
            assert len(f16_live) == idx
        else:
            assert f16_live == []

    # Bit-for-bit identity of codec-scale.f32 and every fused.i8g128 vs two-step!
    assert (boot_dir / "codec-scale.f32").read_bytes() == (
        two_step_boot2_dir / "codec-scale.f32"
    ).read_bytes()
    assert record(boot_res["feature_codec"])["scale_sha256"] == two_step_rep["scale_sha256"]
    boot_doc = read_json(boot_dir / "corpus.json")
    two_doc = read_json(two_step_boot2_dir / "corpus.json")
    for b_row, t_row in zip(
        sequence(boot_doc["records"]), sequence(two_doc["records"]), strict=True
    ):
        b_feat = resolve_ref(sequence(record(b_row)["files"])[0], boot_dir, verify=True)
        t_feat = resolve_ref(sequence(record(t_row)["files"])[0], two_step_boot2_dir, verify=True)
        assert b_feat.read_bytes() == t_feat.read_bytes()

    # 3. Mode 1: Pre-fitted --scale-file (ZERO fused.f16 scratch EVER, ZERO scratch/ dir!).
    log_path.unlink(missing_ok=True)
    sf_dir = tmp_path / "rf_fit_i8_scale_file"
    sf_res = replay_and_fuse(
        fit_spec,
        base_g,
        sf_dir,
        dtype=CODEC_DTYPE,
        rows=9,
        device="cpu",
        geometry=geom,
        discard_raw=True,
        scale_file=boot_dir / "codec-scale.json",
    )
    assert sf_res["scale_mode"] == "scale_file"
    assert sf_res["bootstrap_records"] == 0
    assert sf_res["bootstrap_f16_bytes"] == 0
    assert not (sf_dir / "scratch").exists()
    sf_events = [
        record(__import__("json").loads(line))
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(
        sequence(ev["live_raw_before"]) == [] and sequence(ev["f16_before"]) == []
        for ev in sf_events
    )
    sf_doc = read_json(sf_dir / "corpus.json")
    for s_row, b_row in zip(
        sequence(sf_doc["records"]), sequence(boot_doc["records"]), strict=True
    ):
        s_feat = resolve_ref(sequence(record(s_row)["files"])[0], sf_dir, verify=True)
        b_feat = resolve_ref(sequence(record(b_row)["files"])[0], boot_dir, verify=True)
        assert s_feat.read_bytes() == b_feat.read_bytes()

    # Calibration shard MUST also be refused when --scale-file is supplied!
    with pytest.raises(ValueError, match="screen"):
        replay_and_fuse(
            cal_spec,
            base_g,
            tmp_path / "rf_cal_i8_sf_denied",
            dtype=CODEC_DTYPE,
            rows=8,
            device="cpu",
            geometry=geom,
            scale_file=boot_dir / "codec-scale.json",
        )

    # First-record bootstrap_bytes limit fails closed when too tight!
    with pytest.raises(ValueError, match="first record exceeds scale_bootstrap_bytes"):
        replay_and_fuse(
            fit_spec,
            base_g,
            tmp_path / "rf_boot_too_tight",
            dtype=CODEC_DTYPE,
            rows=8,
            device="cpu",
            geometry=geom,
            scale_bootstrap_records=2,
            scale_bootstrap_bytes=16,
        )

    # 4. Exhaustive crash-resume matrix across ALL boundaries (A, B, C1, C2, D, E)!
    def _assert_bit_identical_corpus(cand_dir: Path) -> None:
        assert (cand_dir / "codec-scale.f32").read_bytes() == (
            boot_dir / "codec-scale.f32"
        ).read_bytes()
        assert not (cand_dir / "scratch").exists()
        assert list(cand_dir.rglob("fused.f16")) == []
        cand_doc = read_json(cand_dir / "corpus.json")
        assert len(sequence(cand_doc["records"])) == len(fit_ids)
        for c_row, b_row in zip(
            sequence(cand_doc["records"]), sequence(boot_doc["records"]), strict=True
        ):
            c_feat = resolve_ref(sequence(record(c_row)["files"])[0], cand_dir, verify=True)
            b_feat = resolve_ref(sequence(record(b_row)["files"])[0], boot_dir, verify=True)
            assert c_feat.read_bytes() == b_feat.read_bytes()

    # Crash A: fail mid-Phase-1 on fit_ids[1] (leaving partial raw attempt-0/fit_ids[1]/layer-2.f16).
    crash_a = tmp_path / "crash_a"
    log_path.unlink(missing_ok=True)
    write_json(control_path, {"fail_on": fit_ids[1]})
    with pytest.raises(ValueError, match="native capture exited"):
        replay_and_fuse(
            fit_spec,
            base_g,
            crash_a,
            dtype=CODEC_DTYPE,
            rows=8,
            device="cpu",
            geometry=geom,
            scale_bootstrap_records=2,
            fit_stride=4,
        )
    assert (crash_a / "attempt-0" / fit_ids[1] / "layer-2.f16").is_file()
    assert not (crash_a / "codec-scale.json").exists()

    # Negative resume guards on crash_a: cross-format f16 resume & changed bootstrap params fail closed!
    with pytest.raises(ValueError, match="cannot resume"):
        replay_and_fuse(fit_spec, base_g, crash_a, dtype="f16", rows=8, device="cpu", geometry=geom)
    with pytest.raises(ValueError, match="changed codec state"):
        replay_and_fuse(
            fit_spec,
            base_g,
            crash_a,
            dtype=CODEC_DTYPE,
            rows=8,
            device="cpu",
            geometry=geom,
            scale_bootstrap_records=3,
            fit_stride=4,
        )
    # Also cross-format int8 resume on baseline f16 dir fails closed!
    with pytest.raises(ValueError, match="non-codec"):
        replay_and_fuse(
            fit_spec,
            base_g,
            base_f16_dir,
            dtype=CODEC_DTYPE,
            rows=8,
            device="cpu",
            geometry=geom,
            scale_bootstrap_records=2,
        )

    # Clear fault & resume Crash A: must clean attempt-0/fit_ids[1], NOT re-replay fit_ids[0], and match!
    log_path.unlink(missing_ok=True)
    write_json(control_path, {})
    res_a = replay_and_fuse(
        fit_spec,
        base_g,
        crash_a,
        dtype=CODEC_DTYPE,
        rows=8,
        device="cpu",
        geometry=geom,
        scale_bootstrap_records=2,
        fit_stride=4,
    )
    assert res_a["status"] == "complete"
    assert not (crash_a / "attempt-0" / fit_ids[1]).exists()
    a_replayed = [
        string(record(__import__("json").loads(line))["rec_id"])
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert a_replayed == fit_ids[1:]
    _assert_bit_identical_corpus(crash_a)

    # Crash D: fail mid-Phase-2 on fit_ids[3] (leaving partial raw attempt-0/fit_ids[3] + orphan .tmp).
    crash_d = tmp_path / "crash_d"
    log_path.unlink(missing_ok=True)
    write_json(control_path, {"fail_on": fit_ids[3]})
    with pytest.raises(ValueError, match="native capture exited"):
        replay_and_fuse(
            fit_spec,
            base_g,
            crash_d,
            dtype=CODEC_DTYPE,
            rows=8,
            device="cpu",
            geometry=geom,
            scale_bootstrap_records=2,
            fit_stride=4,
        )
    assert (crash_d / "attempt-0" / fit_ids[3] / "layer-2.f16").is_file()
    assert not (crash_d / "scratch").exists()
    (crash_d / ".tmp-abandoned").write_bytes(b"stale")
    uncommitted_cell = crash_d / sha256_bytes(fit_ids[3].encode("utf-8"))
    uncommitted_cell.mkdir(parents=True, exist_ok=True)
    (uncommitted_cell / "partial.bin").write_bytes(b"partial")

    # Tampering codec-scale.f32 before resume MUST fail closed!
    saved_scale_bytes = (crash_d / "codec-scale.f32").read_bytes()
    bad_sb = bytearray(saved_scale_bytes)
    bad_sb[0] ^= 0xFF
    (crash_d / "codec-scale.f32").write_bytes(bytes(bad_sb))
    write_json(control_path, {})
    with pytest.raises(ValueError, match="sha256 mismatch"):
        replay_and_fuse(
            fit_spec,
            base_g,
            crash_d,
            dtype=CODEC_DTYPE,
            rows=8,
            device="cpu",
            geometry=geom,
            scale_bootstrap_records=2,
            fit_stride=4,
        )
    (crash_d / "codec-scale.f32").write_bytes(saved_scale_bytes)

    # Resume Crash D cleanly: must replay ONLY fit_ids[3:] and clean orphans!
    log_path.unlink(missing_ok=True)
    res_d = replay_and_fuse(
        fit_spec,
        base_g,
        crash_d,
        dtype=CODEC_DTYPE,
        rows=8,
        device="cpu",
        geometry=geom,
        scale_bootstrap_records=2,
        fit_stride=4,
    )
    assert res_d["status"] == "complete"
    assert not (crash_d / ".tmp-abandoned").exists()
    assert not (crash_d / "attempt-0" / fit_ids[3]).exists()
    d_replayed = [
        string(record(__import__("json").loads(line))["rec_id"])
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert d_replayed == fit_ids[3:]
    _assert_bit_identical_corpus(crash_d)

    # Crash B (post-Phase-1 pre-scale-seal) & Crash C2 (mid-Phase-1b drain after deleting cell 0):
    # Recreate scratch/bootstrap from base_f16_dir's first 2 cells to exercise both exact states!
    crash_c2 = tmp_path / "crash_c2"
    shutil.copytree(boot_dir, crash_c2)
    (crash_c2 / "corpus.json").unlink()
    (crash_c2 / "measurements.json").unlink()
    (crash_c2 / "result.json").unlink()
    # Keep only fit_ids[0] in progress.json; remove fit_ids[1..4] output cells.
    full_prog_rows = [record(r) for r in sequence(read_json(crash_c2 / "progress.json")["records"])]
    write_json(crash_c2 / "progress.json", {"records": [full_prog_rows[0]]})
    for rid in fit_ids[1:]:
        shutil.rmtree(crash_c2 / sha256_bytes(rid.encode("utf-8")))
    # Recreate scratch/bootstrap with fit_ids[0] already deleted (Crash C2!) and fit_ids[1] intact in f16!
    c2_boot = crash_c2 / "scratch" / "bootstrap"
    c2_boot.mkdir(parents=True)
    base_f16_rows = [
        record(r) for r in sequence(read_json(base_f16_dir / "corpus.json")["records"])
    ]
    c2_boot_rows: list[Record] = []
    for idx in range(2):
        rid = fit_ids[idx]
        src_cell = base_f16_dir / sha256_bytes(rid.encode("utf-8"))
        dst_cell = c2_boot / sha256_bytes(rid.encode("utf-8"))
        shutil.copytree(src_cell, dst_cell)
        # Rebase source_metadata inside copied f16 cell relative to dst_cell
        b_meta_p = dst_cell / "fused-metadata.json"
        b_meta = read_json(b_meta_p)
        b_meta["token_replay"] = dict(record(b_meta["token_replay"])) | {
            "source_metadata": file_ref(fit_shard, dst_cell)
        }
        atomic_write_bytes(b_meta_p, canonical_json(b_meta))
        b_ts_p = dst_cell / "token-stream.json"
        b_ts = read_json(b_ts_p)
        b_ts["origin"] = dict(record(b_ts["origin"])) | {
            "source_metadata": file_ref(fit_shard, dst_cell)
        }
        atomic_write_bytes(b_ts_p, canonical_json(b_ts))
        files_refs = [
            file_ref(p, c2_boot)
            for p in sorted(dst_cell.iterdir())
            if p.is_file() and p.name not in {"fused-metadata.json", "fusion-measurement.json"}
        ]
        row_copy = dict(base_f16_rows[idx]) | {
            "metadata": file_ref(b_meta_p, c2_boot),
            "files": files_refs,
        }
        c2_boot_rows.append(row_copy)
    write_json(c2_boot / "progress.json", {"records": c2_boot_rows})

    # Clone for Crash B (before scale seal: remove codec-scale.*, progress.json, output cell 0)
    crash_b = tmp_path / "crash_b"
    shutil.copytree(crash_c2, crash_b)
    (crash_b / "codec-scale.json").unlink()
    (crash_b / "codec-scale.f32").unlink()
    (crash_b / "progress.json").unlink()
    shutil.rmtree(crash_b / sha256_bytes(fit_ids[0].encode("utf-8")))

    # Now delete fit_ids[0] from crash_c2's bootstrap scratch to simulate Crash C2 (already reclaimed)!
    shutil.rmtree(c2_boot / sha256_bytes(fit_ids[0].encode("utf-8")))

    # Resume Crash C2: must NOT re-replay fit_ids[0] or fit_ids[1], only fit_ids[2:]!
    log_path.unlink(missing_ok=True)
    res_c2 = replay_and_fuse(
        fit_spec,
        base_g,
        crash_c2,
        dtype=CODEC_DTYPE,
        rows=8,
        device="cpu",
        geometry=geom,
        scale_bootstrap_records=2,
        scale_bootstrap_bytes=1024 * 1024,
        fit_stride=4,
    )
    assert res_c2["status"] == "complete"
    c2_replayed = [
        string(record(__import__("json").loads(line))["rec_id"])
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert c2_replayed == fit_ids[2:]
    _assert_bit_identical_corpus(crash_c2)

    # Resume Crash B: must seal scale from scratch/bootstrap without re-replaying fit_ids[0..1], replay only [2:]!
    log_path.unlink(missing_ok=True)
    res_b = replay_and_fuse(
        fit_spec,
        base_g,
        crash_b,
        dtype=CODEC_DTYPE,
        rows=8,
        device="cpu",
        geometry=geom,
        scale_bootstrap_records=2,
        scale_bootstrap_bytes=1024 * 1024,
        fit_stride=4,
    )
    assert res_b["status"] == "complete"
    b_replayed = [
        string(record(__import__("json").loads(line))["rec_id"])
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert b_replayed == fit_ids[2:]
    _assert_bit_identical_corpus(crash_b)

    # Crash E: all 5 records committed in progress.json, corpus.json missing -> zero native replay!
    crash_e = tmp_path / "crash_e"
    shutil.copytree(boot_dir, crash_e)
    (crash_e / "corpus.json").unlink()
    (crash_e / "result.json").unlink()
    log_path.unlink(missing_ok=True)
    res_e = replay_and_fuse(
        fit_spec,
        base_g,
        crash_e,
        dtype=CODEC_DTYPE,
        rows=8,
        device="cpu",
        geometry=geom,
        scale_bootstrap_records=2,
        scale_bootstrap_bytes=1024 * 1024,
        fit_stride=4,
    )
    assert res_e["status"] == "complete"
    assert not log_path.exists()
    _assert_bit_identical_corpus(crash_e)

    # 5. Move streaming output away, delete ALL original raw/f16/scale/shard trees -> verify-fused + train + exact resume!
    moved_stream = tmp_path / "moved_final" / "nested" / "streamed_i8"
    moved_stream.parent.mkdir(parents=True)
    shutil.move(str(sf_dir), str(moved_stream))
    shutil.rmtree(boot_dir)
    shutil.rmtree(base_f16_dir)
    shutil.rmtree(two_step_boot2_dir)
    shutil.rmtree(Path(str(fx["raw_tree"])))

    ver = verify_fused_corpus(moved_stream / "corpus.json", shape=geom, slots=4, min_labels=3)
    assert ver["status"] == "verified"
    assert ver["screened"] is True
    assert ver["self_contained"] is True
    assert ver["external_refs"] == 0
    assert ver["decoded_records"] == 5

    # Fresh screened training with separate unmodified f16 calibration corpus -> move again -> exact resume!
    reset_feature_load_stats()
    whole = run_training(
        _make_train_cfg(
            source=src_g,
            baseline=base_g,
            vocabulary=vocab_g,
            corpus=moved_stream / "corpus.json",
            output=tmp_path / "stream_train_whole",
            geometry=geom.to_dict(),
            updates=4,
            checkpoint_every=2,
            calibration=Sample(1, 2, 7),
            calibration_corpus=cal_f16_dir / "corpus.json",
        )
    )
    stats = snapshot_feature_load_stats()
    assert f"{CODEC_DTYPE}:fit" in stats
    assert "fused_float16:fit" not in stats
    assert "fused_float16:calibration" in stats

    moved_stream_2 = tmp_path / "moved_final_2" / "streamed_i8"
    moved_stream_2.parent.mkdir(parents=True)
    shutil.move(str(moved_stream), str(moved_stream_2))
    resumed = run_training(
        _make_train_cfg(
            source=src_g,
            baseline=base_g,
            vocabulary=vocab_g,
            corpus=moved_stream_2 / "corpus.json",
            output=tmp_path / "stream_train_resumed",
            geometry=geom.to_dict(),
            updates=4,
            mode="resume",
            parent=tmp_path / "stream_train_whole" / "checkpoints" / "step-0000002.pt",
            checkpoint_every=2,
            calibration=Sample(1, 2, 7),
            calibration_corpus=cal_f16_dir / "corpus.json",
        )
    )
    assert resumed["last_loss"] == whole["last_loss"]
    assert record(resumed["export"])["sha256"] == record(whole["export"])["sha256"]

    # 6. Tighter capture_limit_bytes accepted by int8 --scale-file when baseline f16 exceeds bound!
    f16_bound = integer(base_f16_res["maximum_feature_bytes"])
    i8_bound = integer(sf_res["maximum_feature_bytes"])
    assert i8_bound < f16_bound
    tight_spec = _make_replay_spec("tight-replay.json", fit_shard, fit_ids, limit_bytes=i8_bound)
    with pytest.raises(ValueError, match="exceeds the declared bound"):
        replay_and_fuse(
            tight_spec,
            base_g,
            tmp_path / "tight_f16_denied",
            dtype="f16",
            rows=8,
            device="cpu",
            geometry=geom,
        )
    tight_i8_dir = tmp_path / "tight_i8_ok"
    tight_res = replay_and_fuse(
        tight_spec,
        base_g,
        tight_i8_dir,
        dtype=CODEC_DTYPE,
        rows=8,
        device="cpu",
        geometry=geom,
        scale_file=moved_stream_2 / "codec-scale.json",
    )
    assert tight_res["status"] == "complete"

    # 7. Crash-resume in --scale-file mode (fail on fit_ids[2] -> resume cleans orphan & replays only [2:])
    sf_crash = tmp_path / "sf_crash"
    write_json(control_path, {"fail_on": fit_ids[2]})
    with pytest.raises(ValueError, match="native capture exited"):
        replay_and_fuse(
            fit_spec,
            base_g,
            sf_crash,
            dtype=CODEC_DTYPE,
            rows=8,
            device="cpu",
            geometry=geom,
            scale_file=moved_stream_2 / "codec-scale.json",
        )
    assert (sf_crash / "attempt-0" / fit_ids[2] / "layer-2.f16").is_file()
    write_json(control_path, {})
    log_path.unlink(missing_ok=True)
    sf_resumed = replay_and_fuse(
        fit_spec,
        base_g,
        sf_crash,
        dtype=CODEC_DTYPE,
        rows=8,
        device="cpu",
        geometry=geom,
        scale_file=moved_stream_2 / "codec-scale.json",
    )
    assert sf_resumed["status"] == "complete"
    assert not (sf_crash / "attempt-0" / fit_ids[2]).exists()
    sf_replayed = [
        string(record(__import__("json").loads(line))["rec_id"])
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sf_replayed == fit_ids[2:]
    assert (
        verify_fused_corpus(sf_crash / "corpus.json", shape=geom, slots=4, min_labels=3)[
            "external_refs"
        ]
        == 0
    )


def test_cli_direct_fuse_and_replay_fuse_int8_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(
        tmp_path / "raw", geometry=geom, records=3, seed=71, feature_dtype="float16"
    )
    monkeypatch.setattr(
        "bitdraft.cli.fuse_corpus",
        lambda corpus, baseline, output, **kw: fuse_corpus(
            corpus, baseline, output, geometry=geom, **kw
        ),
    )
    monkeypatch.setattr(
        "bitdraft.cli.verify_fused_corpus",
        lambda corpus, **kw: verify_fused_corpus(corpus, shape=geom, **kw),
    )
    direct_out = tmp_path / "cli_direct_i8"
    assert (
        cli_main(
            [
                "fuse",
                str(inputs.corpus),
                str(inputs.baseline),
                str(direct_out),
                "--dtype",
                CODEC_DTYPE,
                "--device",
                "cpu",
                "--rows",
                "8",
                "--scale-bootstrap-records",
                "2",
                "--threads",
                "1",
            ]
        )
        == 0
    )
    assert list(direct_out.rglob("fused.f16")) == []
    shutil.rmtree(tmp_path / "raw")
    moved = tmp_path / "cli_direct_moved"
    shutil.move(str(direct_out), str(moved))
    assert (
        cli_main(
            ["verify-fused", str(moved / "corpus.json"), "--min-labels", "3", "--threads", "1"]
        )
        == 0
    )
