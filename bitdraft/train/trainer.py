import math
import os
import signal
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, cast

import numpy as np
import torch
from torch import Tensor

from bitdraft.clock import cuda_sync, now
from bitdraft.config import MAXIMUM_SLOTS, TrainConfig
from bitdraft.io import (
    Record,
    canonical_json,
    integer,
    number,
    rebase_ref,
    record,
    sequence,
    sha256_file,
    string,
    write_json,
)
from bitdraft.model.binary_update import BinaryUpdate, binary_counts
from bitdraft.model.calibration import calibrate
from bitdraft.model.export import export_plain, export_w1m
from bitdraft.model.w1m import W1M, Geometry, Projection, bound_latents, clamp_latents
from bitdraft.model.weights import fusion_identity, load_w1m
from bitdraft.train.dataset import Capture, TrainingCorpus, Window
from bitdraft.train.diagnostics import evaluate_dev, verify_checkpoint_adam

HEAD_ROWS = 128
FINITE_SCAN_UPDATES = 32
CLIP_LIMIT = 1.0
_U8Array: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.uint8]]"
_POPCNT_CPU = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int64)


def label_weights(count: int, device: torch.device | str | None = None) -> Tensor:
    if type(count) is not int or count < 1:
        raise ValueError("positive label count required")
    weights = torch.exp(-torch.arange(count, dtype=torch.float32, device=device) / 7.0)
    return weights / weights.sum()


def _batch_weights(
    lengths: tuple[int, ...],
    total_windows: int,
    device: torch.device,
    cache: dict[int, Tensor] | None = None,
) -> Tensor:
    if cache is not None:
        for length in set(lengths):
            if length not in cache:
                cache[length] = label_weights(length, device)
        return torch.cat([cache[length] for length in lengths]) / total_windows
    cached = {length: label_weights(length, device) / total_windows for length in set(lengths)}
    return torch.cat([cached[length] for length in lengths])


def _packed_signs(value: Tensor) -> Tensor:
    flat = value.detach().reshape(-1)
    if flat.device.type == "cpu":
        packed = cast(_U8Array, np.packbits((flat >= 0).numpy(), bitorder="little"))
        return torch.from_numpy(np.ascontiguousarray(packed))
    bits = flat >= 0
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.nn.functional.pad(bits, (0, pad))
    b = bits.view(-1, 8).to(torch.uint8)
    return (
        b[:, 0]
        | (b[:, 1] << 1)
        | (b[:, 2] << 2)
        | (b[:, 3] << 3)
        | (b[:, 4] << 4)
        | (b[:, 5] << 5)
        | (b[:, 6] << 6)
        | (b[:, 7] << 7)
    )


def _unpacked_signs(value: Tensor, count: int) -> Tensor:
    shifts = torch.arange(8, dtype=torch.uint8, device=value.device)
    return ((value.unsqueeze(-1) >> shifts) & 1).reshape(-1)[:count].bool()


@dataclass
class Clocks:
    dataset: str | None = None
    observed_labels: int = 0
    dataset_labels: int = 0
    successful_update_seconds: float = 0.0
    failed_update_seconds: float = 0.0
    data_seconds: float = 0.0

    def encode(self) -> Record:
        return {
            "dataset": self.dataset,
            "observed_labels": self.observed_labels,
            "dataset_labels": self.dataset_labels,
            "successful_update_seconds": self.successful_update_seconds,
            "failed_update_seconds": self.failed_update_seconds,
            "data_seconds": self.data_seconds,
        }

    @classmethod
    def parse(cls, value: object) -> "Clocks":
        raw = record(value)
        return cls(
            dataset=string(raw["dataset"]) if raw.get("dataset") is not None else None,
            observed_labels=integer(raw.get("observed_labels", 0)),
            dataset_labels=integer(raw.get("dataset_labels", 0)),
            successful_update_seconds=number(raw.get("successful_update_seconds", 0.0)),
            failed_update_seconds=number(raw.get("failed_update_seconds", 0.0)),
            data_seconds=number(raw.get("data_seconds", 0.0)),
        )


class Telemetry:
    def __init__(self, model: W1M) -> None:
        self.projections: tuple[tuple[str, Projection], ...] = tuple(model.named_projections())
        self.device = model.vocabulary.device
        self._popcnt = _POPCNT_CPU.to(self.device)
        self.counts = {
            name: torch.zeros(2, dtype=torch.float64, device=self.device)
            for name, _ in self.projections
        }
        self.signs: dict[str, Tensor] | None = None
        self.started = 0
        self.labels = 0
        self.seconds = 0.0
        self.reset()

    def reset(self) -> None:
        self.updates = 0
        self.norm_sums: dict[str, Tensor] = {}
        self.norm_last: dict[str, Tensor] = {}
        self.factor_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        self.factor_last = torch.ones((), dtype=torch.float64, device=self.device)
        self.acted = torch.zeros((), dtype=torch.int64, device=self.device)
        for name, module in self.projections:
            self.counts[name].zero_()
            module.observed = 0

    def begin(self, updates: int, clocks: Clocks) -> None:
        if self.signs is None:
            self.signs = {
                name: _packed_signs(module.latent_sign) for name, module in self.projections
            }
            self.started = updates
            self.labels = clocks.observed_labels
            self.seconds = clocks.successful_update_seconds
            self.reset()

    def attach(self) -> None:
        for name, module in self.projections:
            module.statistics = self.counts[name]

    def detach(self) -> None:
        for _, module in self.projections:
            module.statistics = None

    def record_norms(self, family_norms: dict[str, Tensor]) -> None:
        with torch.no_grad():
            for family, norm in family_norms.items():
                norm64 = norm.double()
                self.norm_last[family] = norm64
                previous = self.norm_sums.get(family)
                self.norm_sums[family] = norm64 if previous is None else previous + norm64

    def gradients(self, families: dict[str, list[Tensor]]) -> None:
        with torch.no_grad():
            family_norms: dict[str, Tensor] = {}
            for family, grads in families.items():
                if not grads:
                    continue
                norms = torch._foreach_norm(grads, 2.0)
                family_norms[family] = torch.stack([n.square() for n in norms]).sum().sqrt()
            self.record_norms(family_norms)

    def clipping(self, total: Tensor) -> None:
        with torch.no_grad():
            factor = torch.clamp(CLIP_LIMIT / (total.double() + 1e-6), max=1.0)
            self.factor_last = factor
            self.factor_sum = self.factor_sum + factor
            self.acted = self.acted + (factor < 1).to(torch.int64)
        self.updates += 1

    def snapshot(self, updates: int, clocks: Clocks) -> Record | None:
        if self.signs is None:
            return None
        measured = max(1, self.updates)
        flips: dict[str, int] = {}
        bounded = total = 0
        current: dict[str, Tensor] = {}
        inputs: Record = {}
        with torch.no_grad():
            for name, module in self.projections:
                latent = module.latent_sign.detach()
                cur_packed = _packed_signs(latent)
                flips[name] = int(self._popcnt[(cur_packed ^ self.signs[name]).long()].sum())
                bounded += int((latent.abs() >= 1).sum())
                total += latent.numel()
                current[name] = cur_packed
                clipped, zero = float(self.counts[name][0]), float(self.counts[name][1])
                observed = module.observed
                inputs[name] = {
                    "inputs": observed,
                    "clipped_share": clipped / observed if observed else None,
                    "zero_code_share": zero / observed if observed else None,
                }
        seconds = clocks.successful_update_seconds - self.seconds
        labels = clocks.observed_labels - self.labels
        result: Record = {
            "since_updates": self.started,
            "updates": self.updates,
            "gradient_norms": {
                family: {"last": float(self.norm_last[family]), "mean": float(value) / measured}
                for family, value in self.norm_sums.items()
            },
            "clipping": {
                "limit": CLIP_LIMIT,
                "last_factor": float(self.factor_last),
                "mean_factor": float(self.factor_sum) / measured if self.updates else 1.0,
                "acted": int(self.acted),
            },
            "signs": {
                "flipped": sum(flips.values()),
                "flipped_share": sum(flips.values()) / total,
                "by_projection": cast(Record, flips),
                "at_bound_share": bounded / total,
            }
            if total
            else None,
            "inputs": inputs,
            "memory": {
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            }
            if self.device.type == "cuda"
            else None,
            "labels_per_second": labels / seconds if seconds > 0 else None,
        }
        self.signs = current
        self.started = updates
        self.labels = clocks.observed_labels
        self.seconds = clocks.successful_update_seconds
        self.reset()
        return result


class Trainer:
    def __init__(self, model: W1M, corpus: TrainingCorpus, config: TrainConfig) -> None:
        if corpus.calibration_only:
            raise ValueError("calibration-only records cannot enter training")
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
        self.last_ce_loss: float | None = None
        self.last_kl_loss: float | None = None
        self.soft_positions_used = 0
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
            if config.binary_update == "reference"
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
        self.telemetry = Telemetry(model) if config.telemetry else None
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
            raise ValueError("frozen model buffer mutated during training")

    def verify_finite(self) -> None:
        checks = [torch.isfinite(p).all() for p in self.model.parameters()]
        if checks and not bool(torch.stack(checks).all()):
            raise ValueError("nonfinite model parameter detected")

    def _resume_inputs(self) -> Record:
        return {
            "dataset": self.corpus.dataset_sha256,
            "components": self.corpus.component_digests,
            "min_labels": self.corpus.min_labels,
            "tails": self.corpus.allow_tails,
            "slots": self.corpus.slots,
            "seed": self.corpus.seed,
            "grouping": self.corpus.grouping.encode(),
            "source": self.model.source_sha256,
            "baseline": self.model.baseline_sha256,
            "vocabulary": self.model.vocabulary_sha256,
        }

    def _label_tensors(
        self, windows: tuple[Window, ...], size: int, total_windows: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        device = self.model.vocabulary.device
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
        targets = labels.shape[0]
        distill = self.config.distillation
        use_kl = distill is not None and distill.active
        batch_soft_ids: Tensor | None = None
        batch_soft_lps: Tensor | None = None
        if use_kl:
            assert distill is not None
            if (
                capture.soft_ids is None
                or capture.soft_logprobs is None
                or capture.soft_index is None
            ):
                raise ValueError("KL distillation enabled but capture lacks soft targets")
            if capture.soft_ids.shape[1] < distill.top_k:
                raise ValueError(
                    "capture soft target top_k smaller than requested distillation top_k"
                )
            lengths = tuple(min(len(w.labels), size - 1) for w in windows)
            soft_rows = [
                capture.soft_index[w.anchor + offset]
                for w, length in zip(windows, lengths, strict=True)
                for offset in range(length)
            ]
            row_idx = torch.tensor(soft_rows, dtype=torch.int64, device=capture.soft_ids.device)
            batch_soft_ids = capture.soft_ids.index_select(0, row_idx)[:, : distill.top_k].to(
                hidden.device, non_blocking=True
            )
            batch_soft_lps = capture.soft_logprobs.index_select(0, row_idx)[:, : distill.top_k].to(
                hidden.device, non_blocking=True
            )
        ce_total = torch.zeros((), device=hidden.device)
        kl_total = torch.zeros((), device=hidden.device)
        for start in range(0, targets, HEAD_ROWS):
            end = start + HEAD_ROWS
            logits = self.model.scores(head[start:end])
            ce = torch.nn.functional.cross_entropy(logits, labels[start:end], reduction="none")
            if use_kl:
                assert (
                    distill is not None
                    and batch_soft_ids is not None
                    and batch_soft_lps is not None
                )
                t_ids = batch_soft_ids[start:end].long()
                inv_temp = 1.0 / distill.temperature
                t_scaled = batch_soft_lps[start:end].float() * inv_temp
                t_log_probs = torch.log_softmax(t_scaled, dim=-1)
                t_probs = torch.softmax(t_scaled, dim=-1)
                s_log_probs = torch.log_softmax(logits.float() * inv_temp, dim=-1).gather(-1, t_ids)
                kl = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1) * (
                    distill.temperature * distill.temperature
                )
                losses = (1.0 - distill.alpha) * ce + distill.alpha * kl
                ce_total = ce_total + (ce * weights[start:end]).sum().detach()
                kl_total = kl_total + (kl * weights[start:end]).sum().detach()
            else:
                losses = ce
            loss = (losses * weights[start:end]).sum()
            torch.autograd.backward(loss)
            total = total + loss.detach()
        if not bool(torch.isfinite(total)) or head.grad is None:
            raise ValueError("nonfinite loss")
        if use_kl:
            self.soft_positions_used += int(targets)
            self.last_ce_loss = float(ce_total)
            self.last_kl_loss = float(kl_total)
        torch.autograd.backward(selected, head.grad)
        return total

    def update(
        self,
        capture: Capture,
        windows: tuple[Window, ...],
        slots: int,
        piece_limit: int | None = None,
    ) -> float:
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
            # Share one _foreach_norm pass in parameter order so telemetry=True is bit-identical to clip_grad_norm_.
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
                        raise RuntimeError(
                            "The total norm of order 2.0 for gradients from `parameters` is non-finite, so it cannot be clipped."
                        )
                    torch.nn.utils.clip_grads_with_norm_(all_params, CLIP_LIMIT, norm)
            else:
                norm = torch.zeros((), device=self.model.vocabulary.device)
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
        if self.config.optimization.latent_multiple is not None:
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
        self.updates += 1
        self.cursor += 1
        self.last_loss = float(loss.detach())
        return self.last_loss

    def step(self) -> float:
        self.verify_frozen()
        data_began = now()
        capture, windows, piece_limit = self.corpus.sample(self.cursor)
        self.clocks.data_seconds += now() - data_began
        is_cuda = self.model.vocabulary.device.type == "cuda"
        if is_cuda:
            cuda_sync()
        began = now()
        complete = False
        try:
            loss = self.update(capture, windows, self.config.slots, piece_limit)
            complete = True
            labels = sum(min(len(w.labels), self.config.slots - 1) for w in windows)
            self.clocks.observed_labels += labels
            self.clocks.dataset_labels += labels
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
        device = self.model.vocabulary.device.type
        state: dict[str, object] = {
            "schema": "checkpoint-v2",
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
        self._verify_adam(
            cast(Record, state["optimizer"]),
            self.updates,
            self.cursor,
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

    def _ensure_checkpoint(self) -> Path:
        if self._last_saved_checkpoint is not None:
            saved_updates, saved_path = self._last_saved_checkpoint
            if saved_updates == self.updates and saved_path.is_file():
                return saved_path
        return self.save_checkpoint()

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

    def _verify_adam(
        self,
        saved: Record,
        updates: int,
        cursor: int,
        *,
        optimizer_age: int | None = None,
    ) -> int:
        current = [
            record(group)
            for group in sequence(cast(Record, self.optimizer.state_dict())["param_groups"])
        ]
        return verify_checkpoint_adam(
            self.model,
            saved,
            updates,
            cursor,
            optimizer_groups=current,
            optimizer_age=optimizer_age,
        )

    def restore(self, path: Path, mode: Literal["resume", "continue", "branch"] = "resume") -> None:
        if mode not in ("resume", "continue", "branch"):
            raise ValueError("restore mode must be resume, continue, or branch")
        if self.model.plain and mode == "branch":
            raise ValueError("plain feed-forward models support fresh, resume, and continue")
        state = record(
            cast(object, torch.load(path, map_location="cpu", weights_only=True, mmap=True))
        )
        schema = state.get("schema")
        if schema not in ("checkpoint-v2", 3, 4, 5):
            raise ValueError("unsupported checkpoint schema: " + str(schema))
        if (
            state.get("geometry") != self.model.geometry.to_dict()
            or state.get("mask") != self.model.mask
            or integer(state.get("gate_up_bits", 4)) != self.model.gate_up_bits
        ):
            raise ValueError("checkpoint geometry, mask, or gate_up_bits mismatch")
        if type(state.get("plain")) is not bool or state.get("plain") != self.model.plain:
            raise ValueError("checkpoint plain mode mismatch")
        current_inputs = self._resume_inputs()
        if not isinstance(state.get("resume_inputs"), dict):
            raise ValueError("checkpoint missing model identity")
        saved_inputs = record(state["resume_inputs"])
        for key in ("source", "baseline", "vocabulary"):
            if saved_inputs.get(key) != current_inputs[key]:
                raise ValueError("checkpoint model identity mismatch: " + key)
        saved_device = string(state["device"])
        current_device = self.model.vocabulary.device.type
        if mode in ("resume", "continue") and saved_device != current_device:
            raise ValueError("exact resume/continue device mismatch")
        saved_recipe = string(state["recipe"]) if "recipe" in state else string(state["config"])
        if mode == "resume" and saved_recipe != self.recipe:
            raise ValueError("resume recipe mismatch")
        saved_updates = integer(state["updates"])
        saved_cursor = integer(state["cursor"])
        if saved_updates < 0 or saved_cursor < 0:
            raise ValueError("invalid checkpoint update or cursor count")
        lineage = [string(v) for v in sequence(state.get("lineage", []))]
        if not 0 <= saved_cursor <= saved_updates or (
            not lineage and saved_cursor != saved_updates
        ):
            raise ValueError("checkpoint cursor and updates disagree")
        saved_loss = None
        if mode == "resume":
            saved_clocks = Clocks.parse(state.get("clocks", state.get("accounting")))
            if saved_clocks.dataset != self.corpus.dataset_sha256:
                raise ValueError("resume dataset mismatch")
            if saved_inputs != current_inputs:
                raise ValueError("resume input mismatch")
            if state.get("last_loss") is not None:
                saved_loss = number(state["last_loss"])
        saved_optimizer_age = (
            integer(state["optimizer_age"])
            if "optimizer_age" in state and state["optimizer_age"] is not None
            else None
        )
        if not isinstance(state.get("optimizer"), dict):
            raise ValueError("checkpoint missing optimizer state")
        verified_age = self._verify_adam(
            record(state["optimizer"]),
            saved_updates,
            saved_cursor,
            optimizer_age=saved_optimizer_age,
        )
        if mode in ("resume", "continue"):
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
                for index, value in enumerate(saved_rng):
                    if (
                        not torch.is_tensor(value)
                        or value.dtype != torch.uint8
                        or value.shape != torch.cuda.get_rng_state(index).shape
                    ):
                        raise ValueError("invalid checkpoint CUDA RNG state")
                    cuda_states.append(value)
        saved_model = record(state["model"])
        expected = dict(self.model.named_parameters(remove_duplicate=False))
        if set(saved_model) != set(expected):
            raise ValueError("checkpoint parameter coverage mismatch")
        shared: dict[Tensor, Tensor] = {}
        bounded_latents = self.config.optimization.latent_multiple is not None
        for name, value in saved_model.items():
            if (
                not torch.is_tensor(value)
                or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError("checkpoint tensor shape, dtype, or finiteness mismatch: " + name)
            first = shared.setdefault(expected[name], value)
            if first is not value and not torch.equal(first, value):
                raise ValueError("checkpoint tied parameter mismatch: " + name)
            if bounded_latents and name.endswith(".latent_sign") and bool(value.abs().amax() > 1):
                raise ValueError("checkpoint sign master outside [-1,1]")
            if (
                not self.model.plain
                and (
                    ("gain" in self.model.features.off and name.endswith(".log_gain"))
                    or ("midpoint" in self.model.features.off and name.endswith(".midpoint"))
                )
                and bool((value != 0).any())
            ):
                raise ValueError("checkpoint off feature parameter not at identity: " + name)
        with torch.no_grad():
            for name, param in expected.items():
                param.copy_(cast(Tensor, saved_model[name]))
        if self._binary is not None:
            self._binary.refresh()
        parent_sha = sha256_file(path)
        if mode in ("resume", "continue"):
            opt_state = record(state["optimizer"])
            saved_groups = sequence(opt_state["param_groups"])
            fresh_groups = sequence(
                cast(dict[str, object], self.optimizer.state_dict())["param_groups"]
            )
            merged_groups = [
                {
                    **record(fresh),
                    "lr": float(cast(float, record(saved)["lr"])),
                }
                for saved, fresh in zip(saved_groups, fresh_groups, strict=True)
            ]
            raw_states = opt_state.get("state")
            sanitized_state: dict[int, dict[str, Tensor]] = {}
            if isinstance(raw_states, dict) and raw_states:
                params = [
                    param for values in self.model.parameter_groups().values() for param in values
                ]
                for index, param in enumerate(params):
                    saved_entry = record(raw_states[index])
                    step_tensor = cast(Tensor, saved_entry["step"]).detach().contiguous().clone()
                    clean_entry: dict[str, Tensor] = {"step": step_tensor}
                    for key in ("exp_avg", "exp_avg_sq"):
                        moment = cast(Tensor, saved_entry[key]).detach()
                        fresh_moment = torch.empty_like(
                            param,
                            dtype=param.dtype,
                            device=moment.device,
                            memory_format=torch.preserve_format,
                        )
                        fresh_moment.copy_(moment)
                        clean_entry[key] = fresh_moment
                    sanitized_state[index] = clean_entry
            self.optimizer.load_state_dict(
                cast(
                    dict[str, object],
                    {"state": sanitized_state, "param_groups": merged_groups},
                )
            )
            torch.set_rng_state(cast(Tensor, rng))
            if current_device == "cuda":
                torch.cuda.set_rng_state_all(cuda_states)
            self.updates = saved_updates
            self.cursor = saved_cursor if mode == "resume" else 0
            self.optimizer_age = verified_age
            self.lineage = lineage if mode == "resume" else [*lineage, parent_sha]
            if mode == "resume":
                self.clocks = saved_clocks
                self.last_loss = saved_loss
                expected_ckpt = self.checkpoints_dir / f"step-{self.updates:07d}.pt"
                self._last_saved_checkpoint = (
                    (self.updates, expected_ckpt)
                    if path.resolve() == expected_ckpt.resolve()
                    else None
                )
            else:
                self._last_saved_checkpoint = None
            self.last_gradient_norm = number(state.get("gradient_norm", 0.0))
        else:
            self.optimizer.state.clear()
            self.optimizer.zero_grad(set_to_none=True)
            self.cursor = 0
            self.optimizer_age = 0
            self.updates = (
                0 if self.config.optimization.schedule.start_update == 0 else saved_updates
            )
            self.lineage = [*lineage, parent_sha]
            self._last_saved_checkpoint = None
            self.last_loss = None
            self.last_ce_loss = None
            self.last_kl_loss = None
            self.soft_positions_used = 0
            self.last_gradient_norm = 0.0
            self.pieces = 0
            self.split_steps = 0
            self.max_pieces = 0
            self.clocks = Clocks(dataset=self.corpus.dataset_sha256)
            for key in self.binary_counts:
                self.binary_counts[key] = 0
            if self.telemetry is not None:
                self.telemetry.signs = None
                self.telemetry.reset()
        self.model.verify_features()
        self.verify_frozen()

    def export(self, output_path: Path) -> Record:
        if self.config.plain:
            if self.config.table_quantizer is None:
                raise ValueError("plain export requires table_quantizer")
            return export_plain(
                self.model, self.config.baseline, self.config.table_quantizer, output_path
            )
        return export_w1m(
            self.model, output_path, metadata={"dflash.w1ax.config_hash": self.recipe}
        )

    def train(self) -> Record:
        cfg = self.config
        if self.updates > cfg.updates:
            raise ValueError("checkpoint exceeds requested update budget")
        if self.updates >= cfg.updates and cfg.mode != "resume":
            raise ValueError("checkpoint already reached requested update budget")
        stopped = False

        def _handle_signal(_signum: int, _frame: object) -> None:
            nonlocal stopped
            stopped = True

        def stop_requested() -> bool:
            return stopped

        prev_term = signal.signal(signal.SIGTERM, _handle_signal)
        prev_int = signal.signal(signal.SIGINT, _handle_signal)
        last_dev = -1
        last_ckpt = self.updates
        losses: list[float] = []
        dev_slots = min(MAXIMUM_SLOTS, self.model.geometry.slots)
        try:
            self._log(
                {
                    "event": "start",
                    "mode": cfg.mode,
                    "binary_update": cfg.binary_update,
                    "recipe": self.recipe,
                    "updates": self.updates,
                    "target_updates": cfg.updates,
                    "cursor": self.cursor,
                    "groups_per_pass": self.corpus.groups_per_pass,
                    "windows": self.corpus.count,
                    "unique_positions": self.corpus.unique_positions,
                }
            )
            if cfg.mode == "fresh" and cfg.initial_export:
                init_export = self.export(cfg.output / "exports" / f"step-{self.updates:07d}.gguf")
                self._log(
                    {"event": "initial_export", "updates": self.updates, "export": init_export}
                )
            while self.updates < cfg.updates and not stop_requested():
                loss = self.step()
                if stop_requested():
                    break
                losses.append(loss)
                if cfg.log_every > 0 and self.updates % cfg.log_every == 0:
                    telem = (
                        self.telemetry.snapshot(self.updates, self.clocks)
                        if self.telemetry is not None
                        else None
                    )
                    self._log(
                        {
                            "event": "progress",
                            "updates": self.updates,
                            "cursor": self.cursor,
                            "loss": loss,
                            "mean_loss": sum(losses) / len(losses),
                            "gradient_norm": self.last_gradient_norm,
                            "binary_counts": self.binary_counts,
                            "clocks": self.clocks.encode(),
                            **(
                                {
                                    "distillation": {
                                        "soft_positions_used": self.soft_positions_used,
                                        "ce_loss": self.last_ce_loss,
                                        "kl_loss": self.last_kl_loss,
                                    }
                                }
                                if cfg.distillation is not None and cfg.distillation.active
                                else {}
                            ),
                            **({"telemetry": telem} if telem is not None else {}),
                        }
                    )
                    losses.clear()
                if (
                    cfg.dev_corpus is not None
                    and cfg.dev_every > 0
                    and self.updates % cfg.dev_every == 0
                    and self.updates < cfg.updates
                    and not stop_requested()
                ):
                    dev_result = evaluate_dev(
                        self.model, cfg.dev_corpus, slots=dev_slots, device=cfg.device
                    )
                    self._log({"event": "dev", "updates": self.updates, "result": dev_result})
                    last_dev = self.updates
                if (
                    cfg.checkpoint_every > 0
                    and self.updates - last_ckpt >= cfg.checkpoint_every
                    and self.updates < cfg.updates
                    and not stop_requested()
                ):
                    ckpt = self.save_checkpoint()
                    self._log({"event": "checkpoint", "updates": self.updates, "path": str(ckpt)})
                    last_ckpt = self.updates

            def _finish_interrupted(checkpoint: Path) -> Record:
                interrupted: Record = {
                    "event": "interrupted",
                    "outcome": "signal-stop",
                    "recipe": self.recipe,
                    "updates": self.updates,
                    "target_updates": cfg.updates,
                    "cursor": self.cursor,
                    "checkpoint": str(checkpoint),
                }
                self._log(interrupted)
                write_json(
                    cfg.output / "result.json",
                    interrupted | {"checkpoint": str(checkpoint.relative_to(cfg.output))},
                )
                return interrupted

            if self.updates < cfg.updates or (
                stop_requested() and cfg.dev_corpus is not None and last_dev != self.updates
            ):
                return _finish_interrupted(self._ensure_checkpoint())
            final_ckpt = self._ensure_checkpoint()
            if cfg.dev_corpus is not None and last_dev != self.updates:
                if stop_requested():
                    return _finish_interrupted(final_ckpt)
                dev_result = evaluate_dev(
                    self.model, cfg.dev_corpus, slots=dev_slots, device=cfg.device
                )
                self._log({"event": "dev", "updates": self.updates, "result": dev_result})
            self.optimizer.zero_grad(set_to_none=True)
            final_export = self.export(cfg.output / "exports" / f"step-{self.updates:07d}.gguf")
            summary: Record = {
                "event": "complete",
                "outcome": "budget-reached",
                "binary_update": cfg.binary_update,
                "binary_counts": self.binary_counts,
                "recipe": self.recipe,
                "target_sha256": self.corpus.target_sha256,
                "isolation_receipt_sha256": self.corpus.isolation_digest,
                "updates": self.updates,
                "cursor": self.cursor,
                "last_loss": self.last_loss,
                "clocks": self.clocks.encode(),
                "checkpoint": str(final_ckpt),
                "export": final_export,
                "pieces": self.pieces,
                "split_steps": self.split_steps,
                "max_pieces": self.max_pieces,
                **(
                    {
                        "distillation": cfg.distillation.encode()
                        | {
                            "soft_positions_used": self.soft_positions_used,
                            "last_ce_loss": self.last_ce_loss,
                            "last_kl_loss": self.last_kl_loss,
                        }
                    }
                    if cfg.distillation is not None and cfg.distillation.active
                    else {}
                ),
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
                if self.model.vocabulary.device.type == "cuda"
                else None,
            }
            self._log(summary)
            write_json(
                cfg.output / "result.json",
                summary
                | {
                    "checkpoint": str(final_ckpt.relative_to(cfg.output)),
                    "export": rebase_ref(final_export, cfg.output),
                },
            )
            return summary
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)


def run_training(config: TrainConfig) -> Record:
    torch.manual_seed(config.seed)
    geometry = Geometry.from_dict(config.geometry)
    with TrainingCorpus(
        config.corpus,
        seed=config.seed,
        grouping=config.grouping,
        shape=geometry,
        slots=config.slots,
        min_labels=config.min_labels,
        allow_tails=config.allow_tails,
        verify=True,
        load_soft=bool(config.distillation is not None and config.distillation.active),
        clearance_bundle=config.clearance_bundle,
        clearance_bundle_sha256=config.clearance_bundle_sha256,
    ) as corpus:
        will_calibrate = config.mode == "fresh" and config.calibration is not None
        model = load_w1m(
            config.source,
            config.baseline,
            config.vocabulary,
            geometry=geometry,
            plain=config.plain,
            features=None if config.plain else config.features,
            latent_multiple=None if will_calibrate else config.optimization.latent_multiple,
            gate_up_bits=config.gate_up_bits,
        )
        model.to(config.device)
        if config.device == "cuda":
            frozen_bytes, trained_bytes = model.resident_bytes()
            config.grouping.admit_device(frozen_bytes, trained_bytes)
        config.output.mkdir(parents=True, exist_ok=True)
        cal_record: Record | None = None
        if will_calibrate and config.calibration is not None:
            if corpus.screened and config.calibration_corpus is None:
                raise ValueError("screened fits require separate calibration")
            if (
                config.calibration_corpus is not None
                and config.clearance_bundle is not None
                and config.calibration_clearance_bundle is None
            ):
                raise ValueError(
                    "portable training with calibration_corpus requires "
                    "calibration_clearance_bundle"
                )
            with (
                TrainingCorpus(
                    config.calibration_corpus,
                    shape=geometry,
                    slots=config.slots,
                    min_labels=config.min_labels,
                    verify=True,
                    calibration_only=True,
                    clearance_bundle=config.calibration_clearance_bundle,
                    clearance_bundle_sha256=config.calibration_clearance_bundle_sha256,
                )
                if config.calibration_corpus
                else nullcontext(corpus)
            ) as calibration:
                if calibration is not corpus and (
                    not corpus.screened
                    or not calibration.screened
                    or calibration.target_sha256 != corpus.target_sha256
                    or calibration.fusion_sha256 != corpus.fusion_sha256
                    or calibration.screen_identities & corpus.screen_identities
                    or not calibration.screen_identities <= corpus.screen_protected
                    or not corpus.screen_identities <= calibration.screen_protected
                ):
                    raise ValueError(
                        "calibration requires matched targets and disjoint screened families"
                    )
                if (
                    calibration is not corpus
                    and corpus.isolation_digest is not None
                    and calibration.isolation_digest is not None
                    and corpus.isolation_digest != calibration.isolation_digest
                ):
                    raise ValueError("fit and calibration corpora isolation receipts disagree")
                cal_record = calibrate(
                    model,
                    calibration,
                    sample=config.calibration,
                    features=config.features,
                    slots=config.slots,
                    device_search=config.binary_update != "reference" and config.device == "cuda",
                    policy=config.calibration_policy,
                )
                if calibration is not corpus:
                    cal_record["corpus_sha256"] = calibration.dataset_sha256
            if config.optimization.latent_multiple is not None:
                bound_latents(model, config.optimization.latent_multiple)
            write_json(config.output / "calibration.json", cal_record)
        trainer = Trainer(model, corpus, config)
        if cal_record is not None:
            trainer._log({"event": "calibration", "values_sha256": cal_record["values_sha256"]})
        if config.mode != "fresh":
            if config.parent is None:
                raise ValueError("parent checkpoint required for " + config.mode)
            trainer.restore(config.parent, mode=config.mode)
        return trainer.train()
