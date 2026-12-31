from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import torch
from sealed_input import SealedRun, require
from train_input import SLOTS, TrainingCorpus
from trainer import dflash2_model, dflash2_trainer
from trainer.dflash2_model import DFlash2Control
from trainer.dflash2_trainer import DFlash2TrainConfig, DFlash2Trainer

from bitdraft.data.protection import canonical_identity
from bitdraft.io import Record, integer, sha256_file
from bitdraft.train.dataset import Capture, Window
from bitdraft.train.trainer import Clocks


def tensor_digest(items: Iterable[tuple[str, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for name, x in items:
        h.update(str((name, tuple(x.shape), x.dtype)).encode())
        for chunk in x.detach().contiguous().reshape(-1).view(torch.uint8).split(32 << 20):
            h.update(chunk.cpu().numpy())
    return h.hexdigest()


@dataclass(frozen=True, kw_only=True)
class FixedWidthConfig(DFlash2TrainConfig):
    slots: int = SLOTS
    width: int
    depth: int

    def __post_init__(self) -> None:
        require(integer(self.slots) == SLOTS, "capacity must be 16")
        require(1 <= integer(self.depth) < integer(self.width) <= SLOTS, "invalid width or depth")
        require(integer(self.head_rows) > 0, "invalid head_rows")
        require(self.mode in ("fresh", "resume"), "exact resume only")
        require((self.mode == "resume") == (self.parent is not None), "resume requires parent")

    def block_spec(self) -> Record:
        return {
            "capacity": self.slots,
            "execution_width": self.width,
            "supervised_depth": self.depth,
        }

    def recipe_hash(self) -> str:
        return canonical_identity(
            {
                "base": super().recipe_hash(),
                "telemetry": self.telemetry,
                "block": self.block_spec(),
                "trainer": sha256_file(Path(dflash2_trainer.__file__)),
                "model": sha256_file(Path(dflash2_model.__file__)),
                "adapter": sha256_file(Path(__file__)),
                "dependencies": sha256_file(Path(__file__).with_name("inputs.sha256")),
            }
        )


@dataclass(frozen=True, kw_only=True)
class _PrefixCorpus(TrainingCorpus):
    depth: int

    def sample(self, cursor: int) -> tuple[Capture, tuple[Window, ...], int | None]:
        capture, admitted, limit = super().sample(cursor)
        windows = tuple(Window(w.anchor, w.labels[: self.depth]) for w in admitted)
        return replace(capture, windows=windows), windows, limit

    def progress(self, cursor: int) -> tuple[int, int, int, int]:
        require(integer(cursor) >= 0, "invalid cursor")
        cycles, remainder = divmod(cursor, len(self))
        policy = self.policy
        labels = pieces = split_steps = max_pieces = group = 0
        for row in self.run.rows:
            stop = row.length - policy.min_labels
            for first in range(row.prompt, stop, policy.group_windows):
                repeats = cycles + int(group < remainder)
                group += 1
                if not repeats:
                    continue
                end = min(first + policy.group_windows, stop)
                limit = policy.piece_limit or policy.group_windows
                count = (end - first + limit - 1) // limit
                pieces += count * repeats
                split_steps += int(count > 1) * repeats
                max_pieces = max(max_pieces, count)
                labels += repeats * sum(
                    min(self.depth, row.length - a - 1) for a in range(first, end)
                )
        return labels, pieces, split_steps, max_pieces


class FixedWidthTrainer(DFlash2Trainer):
    config: FixedWidthConfig
    corpus: _PrefixCorpus

    def __init__(
        self, model: DFlash2Control, corpus: TrainingCorpus, config: FixedWidthConfig
    ) -> None:
        require(type(config) is FixedWidthConfig, "fixed width config required")
        require(corpus.policy.fixture_width is None and not corpus.fused, "full raw taps only")
        require(
            corpus.run.root == Path(__file__).resolve().parent.parent / "fast-writer/synthetic/mixed01"
            and corpus.run.complete_sha256 == "66726708a3b4282ff2cc327f513ce859292a492bb73546dfdb816a0fafb1ef4e",
            "mixed01 synthetic only",
        )
        require(all(t.is_cuda for t in model.state_dict().values()), "CUDA only")
        run = SealedRun.open(corpus.run.root, corpus.run.complete_sha256)
        require(run == corpus.run, "sealed run mismatch")
        run.verify_all()
        prefix = _PrefixCorpus(run, corpus.policy, corpus.binding, depth=config.depth)
        require(prefix.dataset_sha256 == corpus.dataset_sha256, "corpus identity mismatch")
        # The recovered adapter exposes its model guards only through this factory.
        prefix.trainer(model, config)
        super().__init__(model, prefix, config)
        self._initial_parameters = tensor_digest(model.named_parameters())
        self._initial_buffers = tensor_digest(model.named_buffers())
        self._bound_corpus = prefix
        self._bound_geometry = (model.geometry, model.mask, model.plain, model.gate_up_bits)
        self._bound_inputs = self._resume_inputs()
        self._inside_step = False
        self._ready = config.mode == "fresh"

    def _verify_binding(self) -> None:
        require(self.recipe == self.config.recipe_hash(), "fixed width recipe changed")
        require(
            self.corpus is self._bound_corpus and self.corpus.depth == self.config.depth,
            "corpus changed",
        )
        model = self.model
        require(
            self._bound_geometry == (model.geometry, model.mask, model.plain, model.gate_up_bits),
            "model geometry changed",
        )
        require(self._bound_inputs == self._resume_inputs(), "resume inputs changed")
        require(
            self.model.geometry.slots == self.config.slots == self.corpus.slots, "capacity changed"
        )
        require(self.model.block(self.config.width) == self.config.width, "execution width changed")
        self.verify_frozen()

    def _resume_inputs(self) -> Record:
        return super()._resume_inputs() | {
            "block": self.config.block_spec(),
            "initial_parameters": self._initial_parameters,
            "frozen_buffers": self._initial_buffers,
        }

    def step(self) -> float:
        self._verify_binding()
        require(self._ready and not self._inside_step, "trainer not ready")
        self._inside_step = True
        try:
            return super().step()
        finally:
            self._inside_step = False

    def update(
        self,
        capture: Capture,
        windows: tuple[Window, ...],
        slots: int,
        piece_limit: int | None = None,
    ) -> float:
        require(self._inside_step and slots == self.config.slots, "use step() or train()")
        return super().update(capture, windows, self.config.width, piece_limit)

    def _check_progress(
        self, updates: int, cursor: int, age: int, clocks: Clocks
    ) -> tuple[int, int, int]:
        require(updates == cursor == age, "inconsistent update counters")
        labels, pieces, splits, maximum = self.corpus.progress(cursor)
        require(
            clocks.observed_labels == clocks.dataset_labels == labels, "inconsistent label clocks"
        )
        return pieces, splits, maximum

    def save_checkpoint(self, path: Path | None = None) -> Path:
        self._verify_binding()
        require(self._ready and not self._inside_step, "trainer not ready")
        expected = self._check_progress(self.updates, self.cursor, self.optimizer_age, self.clocks)
        require(
            (self.pieces, self.split_steps, self.max_pieces) == expected,
            "inconsistent piece counts",
        )
        return super().save_checkpoint(path)

    def restore(self, path: Path, mode: Literal["resume", "continue"] = "resume") -> None:
        self._verify_binding()
        require(mode == "resume", "exact resume only")
        require(not self._inside_step and not self._ready, "requires fresh resume instance")
        require(
            self.config.parent is not None and path.resolve() == self.config.parent.resolve(),
            "unexpected parent",
        )
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        require(state["recipe"] == self.recipe, "resume recipe mismatch")
        require(
            state["resume_inputs"]["dataset"] == self.corpus.dataset_sha256,
            "resume dataset mismatch",
        )
        counts = self._check_progress(
            integer(state["updates"]),
            integer(state["cursor"]),
            integer(state["optimizer_age"]),
            Clocks.parse(state["clocks"]),
        )
        super().restore(path, mode)
        self.pieces, self.split_steps, self.max_pieces = counts
        self._ready = True
