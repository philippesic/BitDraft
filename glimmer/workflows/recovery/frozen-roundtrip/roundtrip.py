import math
import os
import struct
from dataclasses import replace
from hashlib import sha256
from unittest.mock import patch

import gguf
import numpy as np
import torch
from common import (
    INPUT,
    INPUT_SHA,
    OUT,
    PHASE,
    SOURCE,
    SOURCE_SHA,
    TABLES,
    check,
    finish,
    identity,
    read,
)
from control import FixedProjection, MeasuredControl, account, signatures, snapshot
from sealed_input import PINS, SYNTH1, SealedRun
from train_input import Policy, TrainingCorpus
from trainer import dflash2_gguf as gg
from trainer import dflash2_model as dm
from trainer.dflash2_trainer import DFlash2TrainConfig

from artifacts.recovery.compression.assets import tables
from artifacts.recovery.compression.reload import MappedTables
from bitdraft.config import Optimization
from bitdraft.model.gguf_io import open_gguf
from bitdraft.model.w1m import Projection

V = dm.GLIMMER_VOCAB_SIZE
D = 6656
CFG = dm.DFlash2Geometry.glimmer_official()
MASK = dm.GLIMMER_MASK_TOKEN_ID
FIRST = OUT / "step1.pt"
SECOND = OUT / "step2.pt"


def digest(t):
    return sha256(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


class Tensors:
    def __init__(self, reader):
        self.shapes = dm.dflash2_shapes(CFG, V)
        self.records = gg._tensor_map(reader, "frozen control")
        self.seen = set()

    def __getitem__(self, name):
        assert name not in self.seen
        self.seen.add(name)
        shape = self.shapes[name]
        if dm.is_dflash2_ffn(name):
            item = self.records[name.removesuffix(".weight") + ".w1a1_packed"]
            assert item.tensor_type.name == "I32"
            raw = item.data.view(np.uint8)
            bits = np.unpackbits(raw, axis=-1, bitorder="little").view(np.int8)
            assert bits.shape == shape
            bits *= 2
            bits -= 1
            return torch.from_numpy(bits)
        item = self.records[name]
        assert tuple(reversed(item.shape)) == shape
        if dm.is_dflash2_quantized_table(name):
            assert item.tensor_type.name == "Q4_K"
            value = torch.empty(shape)
            for start in range(0, len(value), 128):
                block = gguf.dequantize(item.data[start : start + 128], item.tensor_type)
                assert np.isfinite(block).all()
                value[start : start + 128].copy_(torch.from_numpy(block))
            return value
        return gg._decode_any_tensor(item, shape)


@torch.no_grad()
def load(path, expected):
    check(path, expected)
    pair = tables()
    assert {name: digest(t) for name, t in zip(TABLES, pair, strict=True)} == TABLES
    print("source and untied BF16 tables verified")
    with open_gguf(path) as r:
        cfg, mask = gg._geometry_from_reader(r)
        assert cfg == replace(CFG, epsilon=float(np.float32(CFG.epsilon))) and mask == MASK
        fields = r.fields
        assert fields["dflash.w1ax.version"].contents() == 2
        assert fields["dflash.w1ax.private_head"].contents() is False
        tensors = Tensors(r)
        assert len(tensors.records) == 121
        assert fields["dflash.w1ax.tensors"].contents() == sorted(
            n for n in tensors.shapes if dm.is_dflash2_ffn(n)
        )
        with patch.object(dm, "Projection", FixedProjection), MappedTables(pair) as mode:
            model = MeasuredControl(tensors, *pair, mask, CFG, vocab_dtype=torch.bfloat16)
        assert dm.Projection is Projection and mode.borrowed == 2
        assert tensors.seen == tensors.shapes.keys()
        model.chunks = []
        for i, layer in enumerate(model.blocks):
            for part in ("gate", "up", "down"):
                p = getattr(layer, part)
                base = f"blk.{i}.ffn_{part}"
                assert p.bits == fields[base + ".w1ax.bits"].contents() == 8
                assert fields[base + ".w1ax.mode"].contents() == 2
                clip = fields[base + ".w1ax.clip"].contents()
                assert math.isfinite(clip) and clip > 0
                rows, cols = p.fixed_sign.shape
                for suffix, target in ((".w1a1_scale", p.scale), (".w1ax_midpoint", p.midpoint)):
                    target.copy_(gg._decode_any_tensor(tensors.records[base + suffix], (rows,)))
                assert p.scale.min() >= 0
                if part != "up":
                    gain = gg._decode_any_tensor(tensors.records[base + ".w1ax_gain"], (cols,))
                    assert gain.min() > 0
                    p.log_gain.copy_(gain.log())
                    p.log_clip.fill_(math.log(clip))
                else:
                    assert p.log_gain is layer.gate.log_gain and p.log_clip is layer.gate.log_clip
                    assert clip == fields[f"blk.{i}.ffn_gate.w1ax.clip"].contents()
        assert len(set(map(id, model.blocks))) == 5
    sizes = account()
    assert model.resident_bytes() == (sizes["frozen"] + sizes["signs"], sizes["parameters"])
    model.source_sha256 = expected
    model.target_tables_sha256 = identity(TABLES)
    frozen = {k: digest(b) for k, b in model.named_buffers() if k not in ("tok_embd", "lm_head")}
    model.baseline_sha256 = identity(frozen)
    print("loaded", path.name, model.resident_bytes(), "frozen body", model.baseline_sha256)
    return model


def state(trainer, gradients):
    params = dict(trainer.model.named_parameters())
    assert len(params) == 72
    opt = trainer.optimizer
    assert len(opt.param_groups) == 5 and set(opt.state) == set(params.values())
    moments = {}
    for k, p in params.items():
        s = opt.state[p]
        assert set(s) == {"exp_avg", "exp_avg_sq", "step"}
        assert s["step"].item() == trainer.updates
        assert all(torch.isfinite(t).all() for t in s.values())
        moments[k] = {name: digest(t) for name, t in s.items()}
    return dict(
        parameters=identity({n: digest(p) for n, p in params.items()}),
        gradients=identity({n: digest(p.grad) for n, p in params.items()}) if gradients else None,
        adam=identity(moments),
        groups=identity(opt.state_dict()["param_groups"]),
        rng=digest(torch.get_rng_state()),
        updates=trainer.updates,
        cursor=trainer.cursor,
        optimizer_age=trainer.optimizer_age,
        loss=trainer.last_loss,
        norm=trainer.last_gradient_norm,
        observed=trainer.clocks.observed_labels,
        dataset_labels=trainer.clocks.dataset_labels,
        lineage=trainer.lineage,
    )


def step(t, index):
    capture, windows, piece = t.corpus.sample(t.cursor)
    assert not capture.fused and capture.features.shape[1] == 5 * D
    assert len(windows) == 1 and len(windows[0].labels) == 15 and piece is None
    t.model.chunks.clear()
    t.step()
    assert t.model.chunks == [[15, V]]
    assert t.updates == t.cursor == t.optimizer_age == index
    assert t.clocks.observed_labels == t.clocks.dataset_labels == index * 15
    assert (
        math.isfinite(t.last_loss)
        and math.isfinite(t.last_gradient_norm)
        and t.last_gradient_norm > 0
    )
    t.verify_finite()
    t.verify_frozen()
    print(
        "step",
        index,
        "anchor",
        windows[0].anchor,
        "loss",
        t.last_loss,
        "norm",
        t.last_gradient_norm,
    )
    return dict(
        anchor=windows[0].anchor, features=list(capture.features.shape), state=state(t, True)
    )


def restore(t, ref):
    check(FIRST, ref["checkpoint"])
    assert t._resume_inputs() == ref["inputs"] and ref["recipe"] == t.recipe
    rejected = {}
    for name in ("source_sha256", "baseline_sha256", "target_tables_sha256"):
        with patch.object(t.model, name, "0" * 64):
            try:
                t.restore(FIRST)
            except ValueError as e:
                assert "checkpoint model identity mismatch" in str(e)
                rejected[name] = str(e)
            else:
                raise AssertionError(name)
    assert not t.optimizer.state and t.cursor == 0
    torch.manual_seed(91234)
    assert digest(torch.get_rng_state()) != ref["first"]["state"]["rng"]
    t.restore(FIRST)
    assert state(t, False) == dict(ref["first"]["state"], gradients=None)
    assert t.clocks.encode() == ref["clocks"]
    assert all(p.grad is None for p in t.model.parameters())
    return rejected


@torch.no_grad()
def inference(model, path):
    check(INPUT, INPUT_SHA)
    with INPUT.open("rb") as f:
        assert struct.unpack("<Iiiii", f.read(20)) == (0x49324644, 8, 5 * D, 1, 16)
        features = torch.zeros(9, 5 * D)
        features[:8].copy_(torch.from_numpy(np.fromfile(f, "<f4", 8 * 5 * D).reshape(8, 5 * D)))
        assert struct.unpack("<8i", f.read(32)) == tuple(range(8))
        ids = struct.unpack("<16i", f.read(64))
        assert ids[1:] == (MASK,) * 15 and struct.unpack("<16i", f.read(64)) == tuple(range(8, 24))
        assert not f.read(1)
    hidden = model.group_hidden(features, (0,) * 8 + (ids[0],), (8,))
    logits = model.scores(hidden)
    assert torch.equal(logits, torch.nn.functional.linear(hidden.bfloat16(), model.lm_head).float())
    candidates, scores, _ = model.selector_lattice(hidden, torch.tensor([ids[0]]))
    draft = dm.greedy_walk_lattice(candidates, scores)[0]
    assert all(torch.isfinite(v).all() for v in (hidden, logits, scores))
    with path.open("xb") as f:
        np.savez(
            f,
            hidden=hidden[0].numpy(),
            logits=logits[0].numpy(),
            candidates=candidates[0].numpy(),
            scores=scores[0].numpy(),
            draft=draft,
        )
    return dict(sha256=check(path), raw_logits=digest(logits), hidden=digest(hidden), draft=draft)


def train():
    run = SealedRun.open(SYNTH1 / "raw", PINS["raw"])
    run.verify_all()
    corpus = TrainingCorpus(run, Policy(group_windows=1, storage="bf16"))
    model = load(SOURCE, SOURCE_SHA)
    trainer = corpus.trainer(
        model,
        DFlash2TrainConfig(
            OUT,
            updates=2,
            slots=16,
            head_rows=128,
            telemetry=False,
            binary_update="reference",
            optimization=Optimization(latent_multiple=None),
            parent=FIRST if PHASE == "resume" else None,
            mode="resume" if PHASE == "resume" else "fresh",
        ),
    )
    initial = snapshot(model)
    before = signatures(model)
    data = dict(
        inputs=trainer._resume_inputs(),
        recipe=trainer.recipe,
        signs=before,
        seal=PINS["raw"],
        geometry=CFG.to_dict(),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        resident=list(model.resident_bytes()),
        optimizer=trainer.config.optimization.encode(),
    )
    if PHASE == "reference":
        data["first"] = step(trainer, 1)
        assert not FIRST.exists()
        trainer.save_checkpoint(FIRST)
        data.update(checkpoint=check(FIRST), clocks=trainer.clocks.encode())
        calls = 2
    else:
        ref = read("reference")
        assert os.getpid() != ref["process"] and all(ref[k] == v for k, v in data.items())
        data["rejected"] = restore(trainer, ref)
        calls = 1
    data["next"] = step(trainer, 2)
    if PHASE == "resume":
        assert data["next"] == ref["next"]
        assert not SECOND.exists()
        trainer.save_checkpoint(SECOND)
        data["checkpoint"] = check(SECOND)
        data["parent"] = check(FIRST, ref["checkpoint"])
    for _, p in model.named_projections():
        assert p.calls == [calls, calls] and p.fixed_sign not in trainer.optimizer.state
    assert signatures(model) == before
    data["signs_after"] = before
    data["calls_per_projection"] = [calls, calls]
    data["groups"] = {}
    names = {p: n for n, p in model.named_parameters()}
    for g in trainer.optimizer.param_groups:
        params = g["params"]
        changed = [int(torch.count_nonzero(p.detach() != initial[names[p]])) for p in params]
        data["groups"][g["name"]] = dict(
            tensors=len(params),
            changed_tensors=sum(n > 0 for n in changed),
            scalars=sum(p.numel() for p in params),
            changed=sum(changed),
            nonzero_grads=sum(bool(p.grad.count_nonzero()) for p in params),
            nonzero_moments=sum(
                all(
                    bool(trainer.optimizer.state[p][k].count_nonzero())
                    for k in ("exp_avg", "exp_avg_sq")
                )
                for p in params
            ),
        )
    print(data["groups"])
    assert all(g["changed"] > 0 for g in data["groups"].values())
    if PHASE == "resume":
        data["inference"] = inference(model, OUT / "before.npz")
    finish(**data)


if __name__ == "__main__":
    torch.manual_seed(31)
    torch.use_deterministic_algorithms(True)
    assert torch.get_num_threads() == 4
    if PHASE in ("reference", "resume"):
        train()
    else:
        assert PHASE == "reload"
        from readback import reload_export

        reload_export(load, inference, signatures)
