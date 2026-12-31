from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from glimmer_writer import codec
from glimmer_writer.spec import GLIMMER_GGUF_TAPS, GLIMMER_HIDDEN_SIZE, GLIMMER_VOCAB_SIZE
import sealed_input
from sealed_input import ASSISTANT, TARGET, SealedRun, digest, require
from trainer.dflash2_model import DFlash2Control
from trainer.dflash2_trainer import DFlash2TrainConfig, DFlash2Trainer

from bitdraft.data.protection import canonical_identity
from bitdraft.io import integer, sha256_bytes, sha256_file
from bitdraft.train.dataset import Capture, Window

SLOTS = 16
MASK = 201818


@dataclass(frozen=True)
class Policy:
    min_labels: int = 15
    group_windows: int = 64
    piece_limit: int | None = None
    storage: Literal["int8", "bf16"] = "int8"
    fixture_width: int | None = None
    reuse_row: bool = False
    pinned: bool = False

    def __post_init__(self):
        require(1 <= integer(self.min_labels) < SLOTS, "min_labels")
        require(1 <= integer(self.group_windows) <= 8192, "group_windows")
        if self.piece_limit is not None:
            require(1 <= integer(self.piece_limit) <= self.group_windows, "piece_limit")
        require(self.storage in ("int8", "bf16"), "storage")
        if self.fixture_width is not None:
            require(1 <= integer(self.fixture_width) <= 256, "synthetic width")


@dataclass(frozen=True)
class FusionBinding:
    complete_sha256: str
    assistant_sha256: str
    fusion_sha256: str

    def verify(self, run: SealedRun):
        require(
            self.complete_sha256 == run.complete_sha256 and self.assistant_sha256 == ASSISTANT,
            "wrong fusion binding",
        )
        require(
            digest(self.fusion_sha256) not in (TARGET, ASSISTANT, run.complete_sha256),
            "expected fusion_identity, not a package or seal digest",
        )


def int8_roundtrip(x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    require(x.ndim == 2 and x.dtype == torch.bfloat16 and x.device.type == "cpu", "codec input")
    width = x.shape[1]
    factors = np.ones(width, dtype="<f4")
    scale_pin = sha256_bytes(factors.tobytes())
    if out is None:
        out = torch.empty_like(x)
    require(
        out.shape == x.shape and out.dtype == x.dtype and out.device == x.device, "codec output"
    )
    for start in range(0, len(x), 64):
        block = x[start : start + 64]
        payload = codec.encode_fused_int8_g128(block.float().numpy(), factors)
        decoded = codec.decode_fused_int8_g128(
            payload,
            expected_tokens=len(block),
            expected_hidden=width,
            expected_scale_sha256=scale_pin,
        )
        out[start : start + len(block)].copy_(decoded)
    return out


def make_windows(tokens, answer, next_answer, start, stop):
    windows = []
    for a in range(start, stop):
        end = min(a + SLOTS, len(tokens))
        require(
            answer[a:end].all().item() and next_answer[a : end - 1].all().item(),
            "anchor or label outside answer",
        )
        windows.append(Window(a, tokens[a + 1 : end]))
    return tuple(windows)


@dataclass(frozen=True)
class TrainingCorpus:
    run: SealedRun
    policy: Policy = Policy()
    binding: FusionBinding | None = None
    ends: tuple[int, ...] = field(init=False)
    _row: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    dataset_sha256: str = field(init=False)
    slots: int = field(init=False, default=SLOTS)
    seed: int = field(init=False, default=0)

    def __post_init__(self):
        if self.fused:
            require(self.binding is not None, "fused input needs an independent FC binding")
            self.binding.verify(self.run)
            require(self.policy.fixture_width is None, "cannot slice a fused projection")
        else:
            require(self.binding is None, "raw input cannot carry a fused binding")
        ends = []
        groups = 0
        step = self.policy.group_windows
        for row in self.run.rows:
            anchors = max(0, row.length - row.prompt - self.policy.min_labels)
            groups += (anchors + step - 1) // step
            ends.append(groups)
        require(groups > 0, "no eligible anchors")
        object.__setattr__(self, "ends", tuple(ends))
        identity = dict(
            schema="official-synthetic-dflash2-v1",
            complete=self.run.complete_sha256,
            features=self.run.kind,
            fusion=self.fusion_sha256,
            slots=self.slots,
            seed=self.seed,
            policy=asdict(self.policy),
            torch=str(torch.__version__),
            numpy=np.__version__,
            adapter=sha256_file(Path(__file__)),
            reader=sha256_file(Path(sealed_input.__file__)),
        )
        if self.policy.storage == "int8":
            identity["codec"] = dict(
                format=codec.CODEC_DTYPE,
                factors="ones",
                group=128,
                source=sha256_file(Path(codec.__file__)),
                delivery="bf16",
            )
        object.__setattr__(self, "dataset_sha256", canonical_identity(identity))

    @property
    def fused(self):
        return self.run.kind == "fused"

    @property
    def fusion_sha256(self):
        return self.binding.fusion_sha256 if self.binding else None

    def __len__(self):
        return self.ends[-1]

    def sample(self, cursor: int) -> tuple[Capture, tuple[Window, ...], int | None]:
        require(integer(cursor) >= 0, "negative cursor")
        group = cursor % len(self)
        ordinal = bisect_right(self.ends, group)
        row = self.run.rows[ordinal]
        before = self.ends[ordinal - 1] if ordinal else 0
        first = row.prompt + (group - before) * self.policy.group_windows
        stop = min(first + self.policy.group_windows, row.length - self.policy.min_labels)
        if self.policy.reuse_row:
            require(not self.fused and self.policy.fixture_width is None, "raw row required")
            if ordinal not in self._row:
                self._row.clear()
                name, tensors = self.run.read(ordinal)
                raw = tensors["raw"]
                tensors["raw"] = int8_roundtrip(raw) if self.policy.storage == "int8" else raw.clone()
                self._row[ordinal] = name, tensors
            name, tensors = self._row[ordinal]
        else:
            name, tensors = self.run.read(ordinal)
        tokens = tuple(tensors["tokens"].tolist())
        windows = make_windows(tokens, tensors["answer"], tensors["next_answer"], first, stop)
        last = windows[-1].anchor
        x = tensors[self.run.kind][:last]
        width = self.policy.fixture_width
        features = x.new_empty((row.length, x.shape[1] if width is None else 5 * width), pin_memory=self.policy.pinned)
        features[last:].zero_()
        if width is None:
            if self.policy.storage == "int8" and not self.policy.reuse_row:
                int8_roundtrip(x, out=features[:last])
            else:
                features[:last].copy_(x)
        else:
            for start in range(0, last, 64):
                block = x[start : start + 64]
                if self.policy.storage == "int8":
                    block = int8_roundtrip(block)
                taps = block.view(len(block), 5, GLIMMER_HIDDEN_SIZE)
                features[start : start + len(block)].view(-1, 5, width).copy_(taps[:, :, :width])
        capture = Capture(
            name, tokens, features, windows, self.fused, self.fusion_sha256, row.category
        )
        return capture, windows, self.policy.piece_limit

    def trainer(self, model: DFlash2Control, config: DFlash2TrainConfig) -> DFlash2Trainer:
        geometry = model.geometry
        width = self.policy.fixture_width or GLIMMER_HIDDEN_SIZE
        require(
            geometry.hidden == width
            and geometry.target_layers == GLIMMER_GGUF_TAPS
            and model.fusion.operand.shape == (width, 5 * width)
            and model.vocab_size == GLIMMER_VOCAB_SIZE
            and model.mask == MASK
            and geometry.epsilon == 1e-5
            and geometry.slots == config.slots == self.slots
            and not geometry.tie_word_embeddings,
            "model, taps, mask or slots mismatch",
        )
        require(
            geometry.logit_scale in (0.0, 1.0) and geometry.final_logit_softcapping == 0.0,
            "inference uses unscaled assistant scores",
        )
        require(
            model.lm_head.is_cuda and config.calibration_sample is None
            and self.run.complete_sha256 == "66726708a3b4282ff2cc327f513ce859292a492bb73546dfdb816a0fafb1ef4e",
            "synthetic mixed01 CUDA checks only",
        )
        return DFlash2Trainer(model, self, config)
