from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.autograd.function import FunctionCtx
from torch.nn import functional as F

from bitdraft.config import Optimization
from bitdraft.glimmer.trainer.dflash2_gguf import (
    _decode_any_tensor,
    _geometry_from_reader,
    _model_norms,
    _tensor_map,
    decode_glimmer_tables,
    stream_dflash2_gguf,
)
from bitdraft.glimmer.trainer.dflash2_model import (
    GLIMMER_VOCAB_SIZE,
    DFlash2Control,
    dflash2_shapes,
)
from bitdraft.glimmer.trainer.dflash2_trainer import DFlash2TrainConfig, DFlash2Trainer
from bitdraft.io import Record, canonical_json, sha256_bytes, sha256_file, write_json
from bitdraft.model.binary_update import BinaryUpdate
from bitdraft.model.export import ExportTensor
from bitdraft.model.gguf_io import FastGGUFWriter, FastTensor, open_gguf
from bitdraft.model.w1m import FeedForwardTable, Projection
from bitdraft.model.weights import gguf_api
from bitdraft.train.dataset import Capture, Window

from .glimmer_parity import TARGET as TARGET
from .glimmer_parity import TARGET_PIN as TARGET_SHA

DEV = Path("artifacts/recovery/compact-down/w1a8-down-Q4_K.gguf")
DEV_SHA = "29bae7edd6fec78d427db3e9160404ab2268c74ae56add2c66980e8cef1e3d26"
PROFILE = "dflash2_ffn14_q4k_down"


def shared_tables(path: Path, rows: tuple[int, ...] | None = None) -> tuple[Tensor, Tensor]:
    if sha256_file(path) != TARGET_SHA:
        raise ValueError("expected the pinned Unsloth target GGUF")
    with open_gguf(path) as reader:
        return decode_glimmer_tables(reader, rows=rows)


class FixedDot(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, codes: Tensor, signs: Tensor) -> Tensor:
        ctx.save_for_backward(signs)
        return F.linear(codes, signs.float())

    @staticmethod
    def backward(ctx: FunctionCtx, gradient: Tensor) -> tuple[Tensor, None]:
        (signs,) = cast(tuple[Tensor], ctx.saved_tensors)  # type: ignore[attr-defined]
        return gradient @ signs.float(), None


class FixedProjection(Projection):
    signs: Tensor

    def __init__(
        self, signs: Tensor, scale: Tensor, midpoint: Tensor, gain: nn.Parameter, clip: nn.Parameter
    ) -> None:
        super().__init__(scale[:, None], 8, gain, clip)
        del self.latent_sign
        self.register_buffer("signs", signs)
        self.scale = nn.Parameter(scale)
        self.midpoint = nn.Parameter(midpoint)

    def _project_quantized(
        self, codes: Tensor, rounded: Tensor, step: Tensor, update: BinaryUpdate | None = None
    ) -> Tensor:
        if update is not None:
            raise ValueError("frozen signs require reference updates")
        dot = cast(Callable[[Tensor, Tensor], Tensor], FixedDot.apply)(codes, self.signs)
        return (dot * self.scale.clamp_min(0)) * step + (
            codes.sum(-1, keepdim=True) * step
        ) * self.midpoint


class FrozenTensors(dict[str, Tensor]):
    def __init__(self, records: dict[str, FastTensor], shapes: dict[str, tuple[int, ...]]) -> None:
        super().__init__()
        self.records = records
        self.shapes = shapes

    def __missing__(self, key: str) -> Tensor:
        item, shape = self.records[key], self.shapes[key]
        if len(shape) != 2:
            return _decode_any_tensor(item, shape)
        out = torch.empty(shape)
        for i in range(0, shape[0], 512):
            block = slice(i, i + 512)
            src = gguf_api().dequantize(item.data[block], item.tensor_type)
            out[block].copy_(torch.from_numpy(np.asarray(src, dtype=np.float32)))
            if not bool(out[block].isfinite().all()):
                raise ValueError("nonfinite frozen tensor")
        return out


def load_hybrid(
    path: Path, digest: str, tables: tuple[Tensor, Tensor], table_digest: str
) -> DFlash2Control:
    if sha256_file(path) != digest:
        raise ValueError("hybrid digest mismatch")
    with open_gguf(path) as reader:
        cfg, mask = _geometry_from_reader(reader)
        if (
            reader.fields["dflash.w1ax.profile"].contents() != PROFILE
            or cfg.layers != 5
            or cfg.logit_scale != 0
            or cfg.final_logit_softcapping != 0
            or cfg.selector_softcap_after_correction
            or cfg.tie_word_embeddings
        ):
            raise ValueError("expected a five-layer, raw-head BitDraft Dev hybrid")
        records = _tensor_map(reader, "BitDraft Dev")
        shapes = dflash2_shapes(cfg, tables[0].shape[0])
        frozen = FrozenTensors(records, shapes)

        def projection(base: str, gate: Projection | None = None) -> FixedProjection:
            rows, cols = shapes[base + ".weight"]
            packed = records[base + ".w1a1_packed"]
            clip = float(reader.fields[base + ".w1ax.clip"].contents())
            if (
                packed.tensor_type.name != "I32"
                or packed.data.shape != (rows, cols // 32)
                or reader.fields[base + ".w1ax.bits"].contents() != 8
                or reader.fields[base + ".w1ax.mode"].contents() != 2
                or not math.isfinite(clip)
                or clip <= 0
            ):
                raise ValueError("invalid W1A8 projection")
            if gate is None:
                gain = _decode_any_tensor(records[base + ".w1ax_gain"], (cols,))
                if not bool((gain > 0).all()):
                    raise ValueError("nonpositive gain")
                log_gain = nn.Parameter(gain.log())
                log_clip = nn.Parameter(torch.tensor(clip).log())
            else:
                log_gain, log_clip = gate.log_gain, gate.log_clip
                if not torch.equal(torch.tensor(clip).log(), log_clip):
                    raise ValueError("unshared gate/up clipping")
            bits = np.unpackbits(packed.data.view(np.uint8), axis=-1, bitorder="little")
            signs = torch.from_numpy(bits.view(np.int8)).mul_(2).sub_(1)
            return FixedProjection(
                signs,
                _decode_any_tensor(records[base + ".w1a1_scale"], (rows,)),
                _decode_any_tensor(records[base + ".w1ax_midpoint"], (rows,)),
                log_gain,
                log_clip,
            )

        def make_ffn(prefix: str) -> tuple[Projection, Projection, Projection | FeedForwardTable]:
            gate = projection(prefix + "ffn_gate")
            up = projection(prefix + "ffn_up", gate)
            if prefix == "blk.4.":
                name = prefix + "ffn_down.weight"
                if records[name].tensor_type.name != "Q4_K":
                    raise ValueError("expected Q4_K final down projection")
                down = FeedForwardTable(frozen[name])
                weight = down.operand.detach()
                del down.operand
                down.register_buffer("operand", weight)
                return gate, up, down
            return gate, up, projection(prefix + "ffn_down")

        model = DFlash2Control(
            frozen,
            *tables,
            mask,
            cfg,
            vocab_dtype=torch.bfloat16,
            ffn_factory=make_ffn,
            borrow_tables=True,
        )
    model.source_sha256 = model.baseline_sha256 = digest
    model.target_tables_sha256 = table_digest
    return model


@torch.no_grad()
def export_fit(model: DFlash2Control, source: Path, output: Path, recipe: str) -> str:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if sha256_file(source) != model.source_sha256:
        raise ValueError("frozen weights changed")
    updates = _model_norms(model)
    with open_gguf(source) as reader:
        writer = FastGGUFWriter(None, "dflash")
        writer.copy_fields(reader, skip={"general.architecture"})
        writer.add_string("dflash.w1ax.config_hash", recipe)
        for name, layer in model.named_projections():
            _, index, part = name.split(".")
            base = f"blk.{index}.ffn_{part}"
            clip = float(layer.log_clip.exp())
            if not math.isfinite(clip) or clip <= 0:
                raise ValueError("nonfinite clipping bound")
            writer.add_float32(base + ".w1ax.clip", clip)
            updates[base + ".w1a1_scale"] = layer.scale
            updates[base + ".w1ax_midpoint"] = layer.midpoint
            if part != "up":
                updates[base + ".w1ax_gain"] = layer.log_gain.exp()
        tensors = []
        for t in reader.tensors:
            data = t.data
            if t.name in updates:
                v = updates.pop(t.name)
                if (
                    t.tensor_type.name != "F32"
                    or v.shape != data.shape
                    or not bool(v.isfinite().all())
                ):
                    raise ValueError("invalid updated tensor " + t.name)
                data = v.detach().cpu().numpy()
            tensors.append(ExportTensor(t.name, data, t.tensor_type, t.tensor_type.name))
        if updates:
            raise ValueError("missing GGUF update tensors")
        stream_dflash2_gguf(output, writer, tensors)
    return sha256_file(output)


@dataclass(frozen=True)
class PilotCorpus:
    dataset_sha256: str
    capture: Capture
    slots: int = 4
    seed: int = 42
    fusion_sha256: None = None

    def sample(self, cursor: int) -> tuple[Capture, tuple[Window, ...], None]:
        return self.capture, (self.capture.windows[cursor],), None


def pilot_corpus(
    tokens: tuple[int, ...], prompt: int, taps: Tensor, row_id: str, digest: str
) -> PilotCorpus:
    if (
        not row_id
        or not 1 <= prompt <= len(tokens) - 7
        or any(type(t) is not int or not 0 <= t < GLIMMER_VOCAB_SIZE for t in tokens)
        or taps.shape != (len(tokens), 33280)
        or not bool(taps.isfinite().all())
    ):
        raise ValueError("pilot needs a complete five-tap TRAIN row with seven generated tokens")
    windows = tuple(Window(a, tokens[a + 1 : a + 4]) for a in (prompt, prompt + 3))
    prefix = taps[: prompt + 7].clone()
    prefix[prompt + 3 :].zero_()
    capture = Capture(row_id, tokens[: prompt + 7], prefix, windows, False)
    return PilotCorpus(sha256_bytes(canonical_json([row_id, digest, prompt, "d3x2-v1"])), capture)


def params_hash(model: DFlash2Control) -> str:
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        digest.update(name.encode())
        digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run_pilot(
    output: Path,
    corpus: PilotCorpus,
    tables: tuple[Tensor, Tensor],
    table_digest: str,
    source: Path,
    source_digest: str,
) -> Record:
    output.mkdir(parents=True, exist_ok=False)
    model = load_hybrid(source, source_digest, tables, table_digest)
    before = params_hash(model)
    cfg = DFlash2TrainConfig(
        output, updates=2, telemetry=False, optimization=Optimization(latent_multiple=None)
    )
    trainer = DFlash2Trainer(model, corpus, cfg)
    print("hybrid loaded", flush=True)
    first = trainer.step()
    checkpoint = trainer.save_checkpoint()
    second = trainer.step()
    expected = params_hash(model)
    if before == expected or trainer.clocks.observed_labels != 6:
        raise ValueError("pilot did not update against six labels")
    print("two steps complete", flush=True)
    resumed = DFlash2Trainer(model, corpus, cfg)
    resumed.restore(checkpoint)
    if resumed.step() != second or params_hash(model) != expected:
        raise ValueError("checkpoint did not reproduce the second update")
    resumed.verify_finite()
    resumed.verify_frozen()
    recipe = sha256_bytes(canonical_json([resumed.recipe, corpus.dataset_sha256, expected]))
    gguf = output / "fit.gguf"
    digest = export_fit(model, source, gguf, recipe)
    print("export complete", flush=True)
    cap = corpus.capture
    anchors = tuple(w.anchor for w in cap.windows)
    with torch.no_grad():
        proposals = model.greedy_draft(cap.features, cap.tokens, anchors, 4)
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    del resumed, trainer, model
    gc.collect()
    reloaded = load_hybrid(gguf, digest, tables, table_digest)
    with torch.no_grad():
        if reloaded.greedy_draft(cap.features, cap.tokens, anchors, 4) != proposals:
            raise ValueError("reloaded GGUF changed the selector walk")
    report: Record = dict(
        schema="bitdraft-dev-frozen-fit-pilot-v1",
        row_id=cap.record_id,
        dataset_sha256=corpus.dataset_sha256,
        source_sha256=source_digest,
        target_sha256=table_digest,
        trainable_parameters=trained,
        frozen_projections=len(reloaded.named_projections()),
        slots=4,
        labels=6,
        anchors=list(anchors),
        losses=[first, second],
        initial_parameter_sha256=before,
        final_parameter_sha256=expected,
        checkpoint_sha256=sha256_file(checkpoint),
        resume_exact=True,
        selector_walks_exact=True,
        gguf_sha256=digest,
        gguf_bytes=gguf.stat().st_size,
    )
    write_json(output / "report.json", report)
    return report


def main() -> None:
    from tools.glimmer_capture import read_row

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("row", type=Path)
    parser.add_argument("digest")
    args = parser.parse_args()
    corpus = pilot_corpus(*read_row(args.row, args.digest))
    print("pilot row verified", flush=True)
    tables = shared_tables(TARGET)
    print("shared tables loaded", flush=True)
    print(json.dumps(run_pilot(args.output, corpus, tables, TARGET_SHA, DEV, DEV_SHA)))


if __name__ == "__main__":
    main()
