import tempfile
import unittest
from pathlib import Path

import torch

from benchmarks.resident import Evaluations
from bitdraft.checkpoints.store import StateRef, Store
from bitdraft.clock import Monotonic
from bitdraft.contracts import Record, record
from bitdraft.data import Artifact
from bitdraft.intent import Intent
from bitdraft.lifecycle import Journal
from bitdraft.numerical.corpus import Corpus
from bitdraft.numerical.entry import export_drafter
from bitdraft.numerical.export import export_w1m
from bitdraft.numerical.k_tables import quantizer_binary
from bitdraft.numerical.weights import load_w1m
from bitdraft.numerical.worker import TensorWorker
from bitdraft.records import canonical, read, reference
from bitdraft.training import Budget, Optimization
from tests.numerical.test_model import authenticated, fixture_corpus, gguf_fixture
from tests.numerical.test_plain import (
    CFG,
    MEMORY,
    PLAIN_RATES,
    baseline_file,
    payloads,
    plain_model,
    quantizer,
)
from tests.numerical.test_trained_attention import attention_model, rates


class RecordingEvaluations(Evaluations):
    def __init__(
        self,
        store: Store,
        training: Path,
        template: Intent,
        status: Record,
    ) -> None:
        self.store = store
        self.training = training
        self.template = template
        self.raw: Record = {"optimizer_seconds_per_evaluation": 60.0}
        self.status = dict(status)
        self.next_limit = 0.0
        self.recorded: list[tuple[StateRef, Artifact, bool]] = []

    def check(
        self, worker: TensorWorker, state: StateRef, drafter: Artifact, final: bool = False
    ) -> None:
        self.recorded.append((state, drafter, final))


def campaign_intent(
    root: Path,
    source: Artifact,
    vocabulary: Artifact,
    corpus_file: Artifact,
    extra: Record,
) -> Intent:
    raw: Record = {
        "schema": 2,
        "objective": "verify resident recovery export dispatch",
        "hypothesis": "recovery export matches regular publication",
        "decision": "adopt unified export dispatcher",
        "risk": "interrupted evaluation recovery fails on non-default export paths",
        "authority_scope": "cpu-fixture",
        "source": reference(source),
        "vocabulary": reference(vocabulary),
        "corpus": reference(corpus_file),
        "parent": None,
        "mode": "fresh",
        "budget": {"updates": 2, "wall_seconds": 60, "attempts": 4, "retries": 0},
        "memory_bytes": MEMORY,
        "state_bytes": 16 * 1024 * 1024,
        "disk_reserve_bytes": 1024 * 1024,
        "backing_available_bytes": 128 * 1024 * 1024,
        "seed": 17,
        "device": "cpu",
        "science_policy": {"id": "fixture", "min_unique_positions": 1, "max_mean_visits": 100.0},
        "code_sha256": "0" * 64,
        "geometry": {
            "hidden": CFG.hidden,
            "intermediate": CFG.intermediate,
            "heads": CFG.heads,
            "kv_heads": CFG.kv_heads,
            "head_dim": CFG.head_dim,
            "layers": CFG.layers,
        },
        "checkpoint_updates": 1,
        "checkpoint_seconds": 60.0,
        **extra,
    }
    return Intent.parse(raw, root)


def record_boundary(training: Path, updates: int) -> None:
    Journal(training).append(
        {
            "kind": "boundary-publication",
            "attempt": "prior",
            "updates": updates,
            "state": {
                "path": str(training / "states" / "prior.bin"),
                "sha256": "0" * 64,
                "bytes": 1,
            },
            "drafter": {
                "path": str(training / "exports" / "prior.bin"),
                "sha256": "1" * 64,
                "bytes": 1,
            },
        }
    )


class TestPlainResidentRecovery(unittest.TestCase):
    def test_interrupted_plain_evaluation_recovers_via_plain_exporter(self) -> None:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix="resident-plain-") as directory:
            root = Path(directory)
            source, vocabulary = gguf_fixture(root, CFG, seed=5)
            built = quantizer(root)
            baseline = baseline_file(root, "coded.gguf", source, built)
            corpus_file = fixture_corpus(root, CFG.hidden)
            corpus = Corpus(corpus_file, 17, MEMORY, CFG.hidden)
            intent = campaign_intent(
                root,
                source,
                vocabulary,
                corpus_file,
                {
                    "frozen_format": "baseline-k",
                    "frozen_baseline": reference(baseline),
                    "feed_forward": "plain",
                    "table_quantizer": reference(built),
                    "optimization": {
                        "step_sizes": PLAIN_RATES,
                        "schedule": {
                            "decay": "constant",
                            "warmup_updates": 0,
                            "start_update": 0,
                            "final_update": None,
                        },
                        "latent_scale": {"kind": "raw"},
                    },
                },
            )
            worker = TensorWorker(
                plain_model(source, vocabulary, baseline),
                corpus,
                intent.recipe,
                optimization=Optimization(dict(PLAIN_RATES)),
            )
            self.assertEqual(
                worker.run(Monotonic(), Budget(1, 60, 1), lambda: False), "update-budget"
            )
            with self.assertRaisesRegex(ValueError, "one-bit feed-forward"):
                export_w1m(
                    worker,
                    source,
                    vocabulary,
                    Store(root / "bad-w1m"),
                    intent.state_bytes,
                    intent.memory_bytes,
                )
            regular = export_drafter(worker, intent, Store(root / "regular-exports"))
            campaign_root = root / "campaign"
            training = campaign_root / "0001-training"
            record_boundary(training, worker.updates)
            hook = RecordingEvaluations(
                Store(campaign_root),
                training,
                intent,
                {
                    "phase": "evaluate",
                    "latest_state": reference(baseline),
                    "latest_drafter": reference(baseline),
                },
            )
            hook.start(worker)
            self.assertEqual(len(hook.recorded), 1)
            state, drafter, final = hook.recorded[0]
            self.assertFalse(final)
            self.assertEqual(drafter.sha256, regular.artifact.sha256)
            self.assertEqual(payloads(drafter.path), payloads(regular.artifact.path))
            saved = read(campaign_root / "status.json")
            self.assertEqual(record(saved["latest_state"])["sha256"], state.artifact.sha256)
            self.assertEqual(record(saved["latest_drafter"])["sha256"], drafter.sha256)

            idle = RecordingEvaluations(
                Store(root / "idle-campaign"),
                training,
                intent,
                {
                    "phase": "train",
                    "latest_state": reference(baseline),
                    "latest_drafter": reference(baseline),
                },
            )
            idle.start(worker)
            self.assertFalse(idle.recorded)


class TestTrainedAttentionResidentRecovery(unittest.TestCase):
    def test_interrupted_attention_evaluation_recovers_with_table_quantizer(self) -> None:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix="resident-attention-") as directory:
            root = Path(directory)
            source, vocabulary = gguf_fixture(root, CFG, seed=5)
            built = quantizer(root)
            baseline = baseline_file(root, "coded.gguf", source, built)
            corpus_file = fixture_corpus(root, CFG.hidden)
            corpus = Corpus(corpus_file, 17, MEMORY, CFG.hidden)
            opt = rates()
            intent = campaign_intent(
                root,
                source,
                vocabulary,
                corpus_file,
                {
                    "frozen_format": "baseline-k",
                    "frozen_baseline": reference(baseline),
                    "attention_tables": "trained",
                    "table_quantizer": reference(built),
                    "optimization": {
                        "step_sizes": dict(opt.step_sizes),
                        "schedule": {
                            "decay": "constant",
                            "warmup_updates": 0,
                            "start_update": 0,
                            "final_update": None,
                        },
                        "latent_scale": {"kind": "raw"},
                    },
                },
            )
            worker = TensorWorker(
                attention_model(source, vocabulary, baseline),
                corpus,
                intent.recipe,
                optimization=opt,
            )
            self.assertEqual(
                worker.run(Monotonic(), Budget(1, 60, 1), lambda: False), "update-budget"
            )
            with self.assertRaisesRegex(ValueError, "table quantizer"):
                export_w1m(
                    worker,
                    source,
                    vocabulary,
                    Store(root / "bad-w1m"),
                    intent.state_bytes,
                    intent.memory_bytes,
                )
            regular = export_drafter(worker, intent, Store(root / "regular-exports"))
            campaign_root = root / "campaign"
            training = campaign_root / "0001-training"
            record_boundary(training, worker.updates)
            hook = RecordingEvaluations(
                Store(campaign_root),
                training,
                intent,
                {
                    "phase": "evaluate",
                    "latest_state": reference(baseline),
                    "latest_drafter": reference(baseline),
                },
            )
            hook.start(worker)
            self.assertEqual(len(hook.recorded), 1)
            state, drafter, final = hook.recorded[0]
            self.assertFalse(final)
            self.assertEqual(drafter.sha256, regular.artifact.sha256)
            self.assertEqual(payloads(drafter.path), payloads(regular.artifact.path))
            saved = read(campaign_root / "status.json")
            self.assertEqual(record(saved["latest_state"])["sha256"], state.artifact.sha256)
            self.assertEqual(record(saved["latest_drafter"])["sha256"], drafter.sha256)

            quantizer_binary(built).path.write_text("#!/usr/bin/env python3\nraise SystemExit(1)\n")
            failing = RecordingEvaluations(
                Store(root / "corrupt-campaign"),
                training,
                intent,
                {
                    "phase": "evaluate",
                    "latest_state": reference(baseline),
                    "latest_drafter": reference(baseline),
                },
            )
            with self.assertRaises(ValueError):
                failing.start(worker)
            self.assertFalse(failing.recorded)


class TestRowsAndInitialResidentRecovery(unittest.TestCase):
    def test_trained_rows_recovery_and_initial_evaluation_branch(self) -> None:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix="resident-rows-") as directory:
            root = Path(directory)
            source, vocabulary = gguf_fixture(root, CFG, seed=5)
            built = quantizer(root)
            baseline = baseline_file(root, "coded.gguf", source, built)
            rows = (2, 7, 9, 13)
            rows_path = root / "rows.json"
            rows_path.write_bytes(canonical({"schema": "vocabulary-rows-v1", "tokens": list(rows)}))
            rows_ref = authenticated(rows_path)
            corpus_file = fixture_corpus(root, CFG.hidden)
            corpus = Corpus(corpus_file, 17, MEMORY, CFG.hidden)
            opt = rates()
            intent = campaign_intent(
                root,
                source,
                vocabulary,
                corpus_file,
                {
                    "frozen_format": "baseline-k",
                    "frozen_baseline": reference(baseline),
                    "vocabulary_rows": reference(rows_ref),
                    "table_quantizer": reference(built),
                    "optimization": {
                        "step_sizes": dict(opt.step_sizes),
                        "schedule": {
                            "decay": "constant",
                            "warmup_updates": 0,
                            "start_update": 0,
                            "final_update": None,
                        },
                        "latent_scale": {"kind": "raw"},
                    },
                },
            )
            model = load_w1m(
                source, vocabulary, MEMORY, CFG, None, "baseline-k", baseline, head_rows=rows
            )
            worker = TensorWorker(model, corpus, intent.recipe, optimization=opt)
            self.assertEqual(
                worker.run(Monotonic(), Budget(1, 60, 1), lambda: False), "update-budget"
            )
            with self.assertRaisesRegex(ValueError, "table quantizer"):
                export_w1m(
                    worker,
                    source,
                    vocabulary,
                    Store(root / "bad-w1m"),
                    intent.state_bytes,
                    intent.memory_bytes,
                )
            regular = export_drafter(worker, intent, Store(root / "regular-exports"))

            initial_root = root / "initial-campaign"
            initial_training = initial_root / "0001-training"
            initial_hook = RecordingEvaluations(
                Store(initial_root),
                initial_training,
                intent,
                {
                    "phase": "evaluate",
                    "latest_state": reference(baseline),
                    "latest_drafter": reference(regular.artifact),
                },
            )
            initial_hook.start(worker)
            self.assertEqual(len(initial_hook.recorded), 1)
            self.assertEqual(initial_hook.recorded[0][1].sha256, regular.artifact.sha256)
            self.assertFalse((initial_training / "exports").exists())

            recovered_root = root / "recovered-campaign"
            recovered_training = recovered_root / "0001-training"
            record_boundary(recovered_training, worker.updates)
            recovered_hook = RecordingEvaluations(
                Store(recovered_root),
                recovered_training,
                intent,
                {
                    "phase": "evaluate",
                    "latest_state": reference(baseline),
                    "latest_drafter": reference(baseline),
                },
            )
            recovered_hook.start(worker)
            self.assertEqual(len(recovered_hook.recorded), 1)
            self.assertEqual(recovered_hook.recorded[0][1].sha256, regular.artifact.sha256)
            self.assertEqual(
                payloads(recovered_hook.recorded[0][1].path), payloads(regular.artifact.path)
            )


class TestStandardW1MResidentRecovery(unittest.TestCase):
    def test_standard_w1m_recovery_marks_final_when_budget_reached(self) -> None:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix="resident-w1m-") as directory:
            root = Path(directory)
            source, vocabulary = gguf_fixture(root, CFG, seed=5)
            corpus_file = fixture_corpus(root, CFG.hidden)
            corpus = Corpus(corpus_file, 17, MEMORY, CFG.hidden)
            intent = campaign_intent(
                root,
                source,
                vocabulary,
                corpus_file,
                {"budget": {"updates": 1, "wall_seconds": 60, "attempts": 2, "retries": 0}},
            )
            model = load_w1m(source, vocabulary, MEMORY, CFG)
            worker = TensorWorker(model, corpus, intent.recipe)
            self.assertEqual(
                worker.run(Monotonic(), Budget(1, 60, 1), lambda: False), "update-budget"
            )
            regular = export_drafter(worker, intent, Store(root / "regular-exports"))
            campaign_root = root / "campaign"
            training = campaign_root / "0001-training"
            record_boundary(training, worker.updates)
            hook = RecordingEvaluations(
                Store(campaign_root),
                training,
                intent,
                {
                    "phase": "evaluate",
                    "latest_state": reference(source),
                    "latest_drafter": reference(source),
                },
            )
            hook.start(worker)
            self.assertEqual(len(hook.recorded), 1)
            _, drafter, final = hook.recorded[0]
            self.assertTrue(final)
            self.assertEqual(drafter.sha256, regular.artifact.sha256)
            self.assertEqual(payloads(drafter.path), payloads(regular.artifact.path))
