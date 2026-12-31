from bisect import bisect_right
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from budget import narrow
from fixed_width import FixedWidthConfig, FixedWidthTrainer, _PrefixCorpus, tensor_digest
from reader import BANK, LIVE, LiveArchive, LiveCorpus
from sealed_input import require
from train_input import MASK, Policy, make_windows
from trainer.dflash2_trainer import DFlash2Trainer

from bitdraft.data.protection import canonical_identity
from bitdraft.io import integer, sha256_file
from bitdraft.model.weights import fusion_identity
from bitdraft.train.dataset import Capture, Window

D = Path(__file__).resolve().parent
POLICY = Policy(group_windows=48, reuse_row=True, pinned=True)
FC = "532efa53705f0eb1be01ce519b738b2ece52187e6e6732394c9aa69d2534733a"
INITIAL = "8df94db7d5208bef5b8a28519c86de03c2697cad247fcfe6a857cf886462d529"
FROZEN = "5151f43b731e73b51865549aca90e8cfdd4f54b30b69dd5133036cdbebe4cf9d"


@dataclass(frozen=True, kw_only=True)
class LivePrefix(LiveCorpus):
    depth: int

    def __post_init__(self):
        super().__post_init__()
        require(self.run.root == BANK and self.run.complete_sha256 == LIVE, "live mixed01 only")
        require(
            replace(self.policy, pinned=True) == POLICY and self.depth in (3, 5),
            "unsupported sampling policy",
        )
        require(self.projection_sha256 == FC, "projection pin")
        source = dict(
            live_corpus=self.dataset_sha256,
            bridge=sha256_file(Path(__file__)),
            dependencies=sha256_file(D / "inputs.sha256"),
            depth=self.depth,
        )
        object.__setattr__(self, "dataset_sha256", canonical_identity(source))

    progress = _PrefixCorpus.progress

    def sample(self, cursor):
        require(integer(cursor) >= 0, "negative cursor")
        group = cursor % len(self)
        ordinal = bisect_right(self.ends, group)
        row = self.run.rows[ordinal]
        before = self.ends[ordinal - 1] if ordinal else 0
        first = row.prompt + (group - before) * self.policy.group_windows
        stop = min(first + self.policy.group_windows, row.length - self.policy.min_labels)
        if ordinal not in self._row:
            self._row.clear()
            self._row[ordinal] = self.run.read(ordinal)
        name, tensors = self._row[ordinal]
        tokens = tuple(tensors["tokens"].tolist())
        admitted = make_windows(tokens, tensors["answer"], tensors["next_answer"], first, stop)
        windows = tuple(Window(w.anchor, w.labels[: self.depth]) for w in admitted)
        last = windows[-1].anchor
        raw = tensors["raw"]
        require(raw.shape == (row.length, 33280) and raw.dtype == torch.bfloat16, "raw geometry")
        features = raw.new_empty(raw.shape, pin_memory=self.policy.pinned)
        features[last:].zero_()
        features[:last].copy_(raw[:last])
        return Capture(name, tokens, features, windows, False, None, row.category), windows, None

    def trainer(self, model, config):
        return PackedTrainer(model, self, config)


class PackedTrainer(FixedWidthTrainer):
    def __init__(self, model, corpus, config):
        require(
            type(config) is FixedWidthConfig
            and type(corpus) is LivePrefix
            and corpus.policy == POLICY,
            "live prefix only",
        )
        require(
            (config.width, config.depth) in ((4, 3), (6, 5)) and corpus.depth == config.depth,
            "wrong execution width or depth",
        )
        require(
            config.calibration_sample is None
            and config.head_rows == 128
            and config.binary_update == "recompute"
            and not config.telemetry,
            "wrong training recipe",
        )
        require(
            model.geometry == narrow
            and model.mask == MASK
            and model.vocab_size == 202048
            and model.gate_up_bits == 8
            and not model.plain
            and model.geometry.slots == config.slots
            and all(x.is_cuda for x in model.state_dict().values()),
            "wrong model",
        )
        require(fusion_identity(model.fusion.operand) == FC, "projection mismatch")
        checked = replace(corpus, run=LiveArchive())
        require(
            corpus.run.root == BANK
            and corpus.run.rows == checked.run.rows
            and corpus.dataset_sha256 == checked.dataset_sha256,
            "live identity mismatch",
        )
        DFlash2Trainer.__init__(self, model, checked, config)
        self._initial_parameters = tensor_digest(model.named_parameters())
        self._initial_buffers = tensor_digest(model.named_buffers())
        require(
            (self._initial_parameters, self._initial_buffers) == (INITIAL, FROZEN),
            "wrong seed or tables",
        )
        self._bound_corpus = checked
        self._bound_geometry = (model.geometry, model.mask, model.plain, model.gate_up_bits)
        self._bound_inputs = self._resume_inputs()
        self._inside_step = False
        self._ready = config.mode == "fresh"

    def _resume_inputs(self):
        return super()._resume_inputs() | dict(
            live_seal=self.corpus.run.complete_sha256, projection=self.corpus.projection_sha256
        )
