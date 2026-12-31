from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, cast

import torch
from torch import Tensor

from bitdraft.clock import cuda_sync, now
from bitdraft.config import (
    BinaryCalibration,
    BinaryMode,
    Features,
    Optimization,
    Sample,
)
from bitdraft.io import (
    Record,
    canonical_json,
    integer,
    number,
    record,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
)
from bitdraft.model.binary_update import BinaryUpdate, binary_counts
from bitdraft.model.w1m import W1M, Projection, clamp_latents
from bitdraft.model.weights import fusion_identity
from bitdraft.train.dataset import Capture, Window
from bitdraft.train.diagnostics import verify_checkpoint_adam
from bitdraft.train.trainer import (
    CLIP_LIMIT,
    FINITE_SCAN_UPDATES,
    Clocks,
    Telemetry,
    _batch_weights,
)

from .dflash2_calibration import calibrate_dflash2
from .dflash2_gguf import export_dflash2_plain, export_dflash2_w1ax
from .dflash2_model import DFlash2Control


class TrainingCorpus(Protocol):
    @property
    def dataset_sha256(self) -> str: ...
    @property
    def slots(self) -> int: ...
    @property
    def seed(self) -> int: ...
    @property
    def fusion_sha256(self) -> str | None: ...
    def sample(self, cursor: int) -> tuple[Capture, tuple[Window, ...], int | None]: ...


@dataclass(frozen=True)
class SyntheticCorpus:
    dataset_sha256: str
    items: tuple[tuple[Capture, tuple[Window, ...], int | None], ...]
    fused: bool = False
    fusion_sha256: str | None = None
    slots: int = 8
    seed: int = 42

    def sample(self, cursor: int) -> tuple[Capture, tuple[Window, ...], int | None]:
        return self.items[cursor % len(self.items)]


@dataclass(frozen=True)
class DFlash2TrainConfig:
    output: Path
    updates: int
    slots: int = 4
    head_rows: int = 128
    binary_update: BinaryMode = "reference"
    optimization: Optimization = field(default_factory=Optimization)
    features: Features = field(default_factory=Features)
    calibration_policy: BinaryCalibration = field(default_factory=BinaryCalibration)
    calibration_sample: Sample | None = None
    keep_checkpoints: int = 2
    telemetry: bool = True
    parent: Path | None = None
    mode: Literal["fresh", "resume", "continue"] = "fresh"

    def __post_init__(self) -> None:
        if type(self.slots) is not int or self.slots < 2:
            raise ValueError("training requires an anchor and at least one mask")
        if type(self.head_rows) is not int or self.head_rows < 1:
            raise ValueError("head_rows must be positive")
        if type(self.updates) is not int or self.updates < 0:
            raise ValueError("updates must be nonnegative")
        if self.binary_update not in ("reference", "guarded", "recompute"):
            raise ValueError("unknown binary update mode")

    def recipe_hash(self) -> str:
        payload: Record = {
            "slots": self.slots,
            "head_rows": self.head_rows,
            "binary_update": self.binary_update,
            "optimization": self.optimization.encode(),
            "features": self.features.encode(),
            "calibration_policy": self.calibration_policy.encode(),
        }
        return sha256_bytes(canonical_json(payload))


class _OptimizerView(W1M):
    def __init__(self, model: DFlash2Control) -> None:
        torch.nn.Module.__init__(self)
        self.model = model
        self.vocabulary = model.lm_head

    def named_projections(self) -> list[tuple[str, Projection]]:
        return self.model.named_projections()

    def parameter_groups(self) -> dict[str, list[torch.nn.Parameter]]:
        return self.model.parameter_groups()


class DFlash2Trainer:
    def __init__(
        self,
        model: DFlash2Control,
        corpus: TrainingCorpus,
        config: DFlash2TrainConfig,
    ) -> None:
        model.block(config.slots)
        if config.optimization.plain != model.plain:
            raise ValueError("plain optimizer and model must match")
        if corpus.fusion_sha256 is not None:
            actual_fusion = fusion_identity(model.fusion.operand)
            if actual_fusion != corpus.fusion_sha256:
                raise ValueError("fused corpus and model fusion table identities differ")
        self.model = model
        self.corpus = corpus
        self.config = config
        self.recipe = config.recipe_hash()
        self.updates = 0
        self.cursor = 0
        self.optimizer_age = 0
        self._last_saved_checkpoint: tuple[int, Path] | None = None
        self.last_loss: float | None = None
        self.last_gradient_norm = 0.0
        self.pieces = 0
        self.split_steps = 0
        self.max_pieces = 0
        self.lineage: list[str] = []
        self.clocks = Clocks(dataset=corpus.dataset_sha256)
        self._projections = tuple(model.named_projections())
        self._scales: list[Tensor] = [module.scale for _, module in self._projections]
        self._weight_cache: dict[int, Tensor] = {}
        self.binary_counts = binary_counts()
        self._active_binary: BinaryUpdate | None = None
        self._binary = (
            None
            if config.binary_update == "reference" or model.plain
            else BinaryUpdate(
                [module.latent_sign for _, module in self._projections],
                config.binary_update == "recompute",
                self.binary_counts,
            )
        )
        self._frozen = {name: (buf, buf._version) for name, buf in model.named_buffers()}
        rates = config.optimization.step_sizes
        param_groups = model.parameter_groups()
        self.optimizer = torch.optim.AdamW(
            [
                {"params": values, "lr": rates[key], "name": key}
                for key, values in param_groups.items()
            ],
            weight_decay=0.0,
            fused=True,
        )
        self.telemetry = Telemetry(_OptimizerView(model)) if config.telemetry else None
        self.metrics_path = config.output / "metrics.jsonl"
        self.checkpoints_dir = config.output / "checkpoints"

    def _log(self, event: Record) -> None:
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("ab") as sink:
            sink.write(canonical_json(event))
            sink.flush()

    def verify_frozen(self) -> None:
        current = dict(self.model.named_buffers())
        if set(current) != set(self._frozen) or any(
            current[name] is not buf or buf._version != version
            for name, (buf, version) in self._frozen.items()
        ):
            raise ValueError("frozen DFlash2 model buffer mutated during training")

    def verify_finite(self) -> None:
        checks = [torch.isfinite(p).all() for p in self.model.parameters()]
        if checks and not bool(torch.stack(checks).all()):
            raise ValueError("nonfinite model parameter detected")

    def _resume_inputs(self) -> Record:
        return {
            "dataset": self.corpus.dataset_sha256,
            "slots": self.corpus.slots,
            "seed": self.corpus.seed,
            "source": self.model.source_sha256,
            "baseline": self.model.baseline_sha256,
            "target_tables": self.model.target_tables_sha256,
        }

    def _label_tensors(
        self, windows: tuple[Window, ...], size: int, total_windows: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        device = self.model.lm_head.device
        lengths = tuple(min(len(w.labels), size - 1) for w in windows)
        indices = [
            idx * size + 1 + offset
            for idx, length in enumerate(lengths)
            for offset in range(length)
        ]
        targets = [
            label for w, length in zip(windows, lengths, strict=True) for label in w.labels[:length]
        ]
        rows = torch.tensor(indices, device=device)
        labels = torch.tensor(targets, dtype=torch.int64, device=device)
        return rows, labels, _batch_weights(lengths, total_windows, device, self._weight_cache)

    def group_loss(
        self,
        capture: Capture,
        windows: tuple[Window, ...],
        slots: int,
        total_windows: int | None = None,
    ) -> Tensor:
        if not windows or any(not w.labels for w in windows):
            raise ValueError("update requires supervised windows")
        size = self.model.block(slots)
        if size < 2:
            raise ValueError("update requires at least two slots")
        if capture.fusion_sha256 is not None and capture.fusion_sha256 != self.corpus.fusion_sha256:
            raise ValueError("capture and corpus fusion identities differ")
        hidden = self.model.group_hidden(
            capture.features,
            capture.tokens,
            tuple(w.anchor for w in windows),
            size,
            capture.fused,
            self._active_binary,
        )
        rows, labels, weights = self._label_tensors(windows, size, total_windows or len(windows))
        selected = hidden.view(-1, hidden.shape[-1]).index_select(0, rows)
        head = selected.detach().requires_grad_()
        total = torch.zeros((), device=hidden.device)
        targets = int(labels.shape[0])
        head_rows = self.config.head_rows
        for start in range(0, targets, head_rows):
            end = start + head_rows
            logits = self.model.scores(head[start:end])
            ce = torch.nn.functional.cross_entropy(logits, labels[start:end], reduction="none")
            loss = (ce * weights[start:end]).sum()
            torch.autograd.backward(loss)
            total = total + loss.detach()
        if not bool(torch.isfinite(total)) or head.grad is None:
            raise ValueError("nonfinite loss")
        torch.autograd.backward(selected, head.grad)
        return total

    def update(
        self,
        capture: Capture,
        windows: tuple[Window, ...],
        slots: int,
        piece_limit: int | None = None,
    ) -> float:
        if slots != self.config.slots or self.recipe != self.config.recipe_hash():
            raise ValueError("update width or recipe changed")
        self.verify_frozen()
        feature_version = capture.features._version
        multiplier = self.config.optimization.schedule.multiplier(self.updates)
        if self._binary is not None:
            self._binary.begin()
        if self.telemetry is not None:
            self.telemetry.begin(self.updates, self.clocks)
            self.telemetry.attach()
        self.optimizer.zero_grad(set_to_none=True)
        self._active_binary = self._binary
        try:
            if piece_limit is None:
                pieces = 1
                loss = self.group_loss(capture, windows, slots, len(windows))
            else:
                if type(piece_limit) is not int or piece_limit < 1:
                    raise ValueError("positive piece_limit required")
                pieces = math.ceil(len(windows) / piece_limit)
                loss = self.group_loss(capture, windows[:piece_limit], slots, len(windows))
                for start in range(piece_limit, len(windows), piece_limit):
                    loss = loss + self.group_loss(
                        capture, windows[start : start + piece_limit], slots, len(windows)
                    )
        finally:
            self._active_binary = None
            if self.telemetry is not None:
                self.telemetry.detach()
        if self._binary is not None:
            self._binary.verify()

        groups = cast(list[dict[str, object]], self.optimizer.param_groups)
        all_params = list(self.model.parameters())
        if self.telemetry is not None:
            all_grads = [p.grad for p in all_params if p.grad is not None]
            if all_grads:
                grad_index = {id(g): idx for idx, g in enumerate(all_grads)}
                with torch.no_grad():
                    per_param = torch._foreach_norm(all_grads, 2.0)
                    family_norms: dict[str, Tensor] = {}
                    for group in groups:
                        idxs = [
                            grad_index[id(p.grad)]
                            for p in cast(list[Tensor], group["params"])
                            if p.grad is not None
                        ]
                        if idxs:
                            family_norms[str(group["name"])] = (
                                torch.stack([per_param[i].square() for i in idxs]).sum().sqrt()
                            )
                    self.telemetry.record_norms(family_norms)
                    norm = cast(Tensor, torch.linalg.vector_norm(torch.stack(per_param), 2.0))
                    if bool(torch.logical_or(norm.isnan(), norm.isinf())):
                        raise RuntimeError("non-finite gradient norm")
                    torch.nn.utils.clip_grads_with_norm_(all_params, CLIP_LIMIT, norm)
            else:
                norm = torch.zeros((), device=self.model.lm_head.device)
        else:
            norm = torch.nn.utils.clip_grad_norm_(all_params, CLIP_LIMIT, error_if_nonfinite=True)

        self.last_gradient_norm = float(norm)
        if self.telemetry is not None:
            self.telemetry.clipping(norm)
        rates = self.config.optimization.step_sizes
        for group in groups:
            group["lr"] = rates[str(group["name"])] * multiplier
        self.optimizer.step()
        self.optimizer_age += 1
        self._last_saved_checkpoint = None
        with torch.no_grad():
            if self._scales:
                torch._foreach_clamp_min_(self._scales, 0.0)
        if not self.model.plain and self.config.optimization.latent_multiple is not None:
            clamp_latents(self.model)
            if self._binary is not None:
                self._binary.after_clamp()
        if (self.updates + 1) % FINITE_SCAN_UPDATES == 0:
            self.verify_finite()
        self.verify_frozen()
        if capture.features._version != feature_version:
            raise ValueError("teacher features mutated during update")
        self.pieces += pieces
        self.split_steps += int(pieces > 1)
        self.max_pieces = max(self.max_pieces, pieces)
        labels = sum(min(len(w.labels), slots - 1) for w in windows)
        self.clocks.observed_labels += labels
        self.clocks.dataset_labels += labels
        self.updates += 1
        self.cursor += 1
        self.last_loss = float(loss.detach())
        return self.last_loss

    def step(self) -> float:
        self.verify_frozen()
        data_began = now()
        capture, windows, piece_limit = self.corpus.sample(self.cursor)
        self.clocks.data_seconds += now() - data_began
        is_cuda = self.model.lm_head.device.type == "cuda"
        if is_cuda:
            cuda_sync()
        began = now()
        complete = False
        try:
            loss = self.update(capture, windows, self.config.slots, piece_limit)
            complete = True
            return loss
        finally:
            if is_cuda:
                cuda_sync()
            elapsed = now() - began
            if complete:
                self.clocks.successful_update_seconds += elapsed
            else:
                self.clocks.failed_update_seconds += elapsed

    def save_checkpoint(self, path: Path | None = None) -> Path:
        self.verify_frozen()
        self.verify_finite()
        target = path or (self.checkpoints_dir / f"step-{self.updates:07d}.pt")
        if self.config.parent is not None and target.resolve() == self.config.parent.resolve():
            raise ValueError("refusing to overwrite parent checkpoint")
        device = self.model.lm_head.device.type
        state: dict[str, object] = {
            "schema": "dflash2-checkpoint-v1",
            "recipe": self.recipe,
            "resume_inputs": self._resume_inputs(),
            "updates": self.updates,
            "cursor": self.cursor,
            "optimizer_age": self.optimizer_age,
            "last_loss": self.last_loss,
            "gradient_norm": self.last_gradient_norm,
            "geometry": self.model.geometry.to_dict(),
            "mask": self.model.mask,
            "plain": self.model.plain,
            "gate_up_bits": self.model.gate_up_bits,
            "device": device,
            "clocks": self.clocks.encode(),
            "lineage": list(self.lineage),
            "model": {
                name: param.detach().cpu()
                for name, param in self.model.named_parameters(remove_duplicate=False)
            },
            "optimizer": cast(dict[str, object], self.optimizer.state_dict()),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None,
        }
        current_groups = [
            record(group)
            for group in sequence(cast(Record, self.optimizer.state_dict())["param_groups"])
        ]
        verify_checkpoint_adam(
            _OptimizerView(self.model),
            cast(Record, state["optimizer"]),
            self.updates,
            self.cursor,
            optimizer_groups=current_groups,
            optimizer_age=self.optimizer_age,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=target.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as sink:
                torch.save(state, sink)
                sink.flush()
                os.fsync(sink.fileno())
            os.replace(tmp, target)
            directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        if path is None:
            self._last_saved_checkpoint = (self.updates, target)
            self._prune_checkpoints()
        return target

    def _prune_checkpoints(self) -> None:
        keep = self.config.keep_checkpoints
        if keep < 1 or not self.checkpoints_dir.is_dir():
            return
        parent_resolved = self.config.parent.resolve() if self.config.parent is not None else None
        files = sorted(self.checkpoints_dir.glob("step-*.pt"))
        excess = len(files) - keep
        for old in files[: max(0, excess)]:
            if parent_resolved is not None and old.resolve() == parent_resolved:
                continue
            old.unlink(missing_ok=True)

    def restore(self, path: Path, mode: Literal["resume", "continue"] = "resume") -> None:
        if mode not in ("resume", "continue"):
            raise ValueError("restore mode must be resume or continue")
        state = record(
            cast(object, torch.load(path, map_location="cpu", weights_only=True, mmap=True))
        )
        if state.get("schema") != "dflash2-checkpoint-v1":
            raise ValueError("unsupported checkpoint schema: " + str(state.get("schema")))
        if (
            state.get("geometry") != self.model.geometry.to_dict()
            or state.get("mask") != self.model.mask
            or integer(state.get("gate_up_bits", 4)) != self.model.gate_up_bits
            or type(state.get("plain")) is not bool
            or state.get("plain") != self.model.plain
        ):
            raise ValueError("checkpoint geometry, mask, plain, or gate_up_bits mismatch")
        current_inputs = self._resume_inputs()
        saved_inputs = record(state["resume_inputs"])
        for key in ("source", "baseline", "target_tables"):
            if saved_inputs.get(key) != current_inputs[key]:
                raise ValueError("checkpoint model identity mismatch: " + key)
        saved_device = string(state["device"])
        current_device = self.model.lm_head.device.type
        if saved_device != current_device:
            raise ValueError("exact resume/continue device mismatch")
        if mode == "resume" and string(state["recipe"]) != self.recipe:
            raise ValueError("resume recipe mismatch")
        saved_updates = integer(state["updates"])
        saved_cursor = integer(state["cursor"])
        saved_clocks = Clocks.parse(state["clocks"])
        if mode == "resume":
            if saved_clocks.dataset != self.corpus.dataset_sha256:
                raise ValueError("resume dataset mismatch")
            if saved_inputs != current_inputs:
                raise ValueError("resume input mismatch")

        saved_optimizer_age = integer(state["optimizer_age"])
        current_groups = [
            record(group)
            for group in sequence(cast(Record, self.optimizer.state_dict())["param_groups"])
        ]
        verify_checkpoint_adam(
            _OptimizerView(self.model),
            record(state["optimizer"]),
            saved_updates,
            saved_cursor,
            optimizer_groups=current_groups,
            optimizer_age=saved_optimizer_age,
        )

        rng = state["rng"]
        if (
            not torch.is_tensor(rng)
            or rng.dtype != torch.uint8
            or rng.shape != torch.get_rng_state().shape
        ):
            raise ValueError("invalid checkpoint CPU RNG state")
        cuda_states: list[Tensor] = []
        if current_device == "cuda":
            saved_rng = sequence(state.get("cuda_rng"))
            if len(saved_rng) != torch.cuda.device_count():
                raise ValueError("checkpoint CUDA RNG device count mismatch")
            for idx, val in enumerate(saved_rng):
                if (
                    not torch.is_tensor(val)
                    or val.dtype != torch.uint8
                    or val.shape != torch.cuda.get_rng_state(idx).shape
                ):
                    raise ValueError("invalid checkpoint CUDA RNG state")
                cuda_states.append(val)

        saved_model = record(state["model"])
        expected = dict(self.model.named_parameters(remove_duplicate=False))
        if set(saved_model) != set(expected):
            raise ValueError("checkpoint parameter coverage mismatch")
        shared: dict[Tensor, Tensor] = {}
        bounded_latents = (
            not self.model.plain and self.config.optimization.latent_multiple is not None
        )
        for name, value in saved_model.items():
            if (
                not torch.is_tensor(value)
                or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError("checkpoint tensor mismatch: " + name)
            first = shared.setdefault(expected[name], value)
            if first is not value and not torch.equal(first, value):
                raise ValueError("checkpoint tied parameter mismatch: " + name)
            if bounded_latents and name.endswith(".latent_sign") and bool(value.abs().amax() > 1):
                raise ValueError("checkpoint sign master outside [-1,1]")
        with torch.no_grad():
            for name, param in expected.items():
                param.copy_(cast(Tensor, saved_model[name]))
        if self._binary is not None:
            self._binary.refresh()

        self.optimizer.load_state_dict(cast(dict[str, object], state["optimizer"]))
        torch.set_rng_state(rng)
        if current_device == "cuda":
            torch.cuda.set_rng_state_all(cuda_states)

        parent_sha = sha256_file(path)
        self.lineage = [string(v) for v in sequence(state.get("lineage", []))]
        self.updates = saved_updates
        self.optimizer_age = saved_optimizer_age
        if mode == "resume":
            self.cursor = saved_cursor
            self.clocks = saved_clocks
            self.last_loss = (
                number(state["last_loss"]) if state.get("last_loss") is not None else None
            )
        else:
            self.lineage.append(parent_sha)
            self.cursor = 0
            self.clocks = Clocks(
                dataset=self.corpus.dataset_sha256,
                observed_labels=saved_clocks.observed_labels,
                successful_update_seconds=saved_clocks.successful_update_seconds,
                failed_update_seconds=saved_clocks.failed_update_seconds,
                data_seconds=saved_clocks.data_seconds,
            )
            self.last_loss = None
        self.last_gradient_norm = number(state.get("gradient_norm", 0.0))

    def train(
        self,
        *,
        baseline: Path | None = None,
        quantizer: Path | None = None,
        export_path: Path | None = None,
    ) -> Record:
        losses: list[float] = []
        grad_norms: list[float] = []
        while self.updates < self.config.updates:
            loss = self.step()
            losses.append(loss)
            grad_norms.append(self.last_gradient_norm)
            self._log(
                {
                    "event": "step",
                    "updates": self.updates,
                    "cursor": self.cursor,
                    "loss": loss,
                    "gradient_norm": self.last_gradient_norm,
                }
            )
        ckpt = self.save_checkpoint()
        export_info: Record | None = None
        if export_path is not None:
            if self.model.plain:
                if baseline is None or quantizer is None:
                    raise ValueError("plain export requires baseline and quantizer paths")
                export_info = export_dflash2_plain(self.model, baseline, quantizer, export_path)
            else:
                export_info = export_dflash2_w1ax(self.model, export_path)
        telemetry_snap = (
            self.telemetry.snapshot(self.updates, self.clocks)
            if self.telemetry is not None
            else None
        )
        return {
            "updates": self.updates,
            "cursor": self.cursor,
            "losses": losses,
            "grad_norms": grad_norms,
            "checkpoint": str(ckpt.resolve()),
            "checkpoint_sha256": sha256_file(ckpt),
            "binary_counts": dict(self.binary_counts),
            "clocks": self.clocks.encode(),
            "telemetry": telemetry_snap,
            "export": export_info,
        }


__all__ = [
    "DFlash2TrainConfig",
    "DFlash2Trainer",
    "SyntheticCorpus",
    "TrainingCorpus",
    "calibrate_dflash2",
]
