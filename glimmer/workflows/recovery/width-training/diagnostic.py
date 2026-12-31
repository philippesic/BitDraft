from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from sealed_input import PINS, SYNTH1, SealedRun, require
from test_adapter import tiny_model, trainer_state
from train_input import Policy, TrainingCorpus
from trainer.dflash2_trainer import DFlash2TrainConfig
from witness import Witness

from bitdraft.data.protection import canonical_identity
from bitdraft.io import sha256_file
from bitdraft.supervision import Window

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["TMPDIR"]).resolve()
ARMS = ((4, 3), (6, 3), (16, 3), (6, 5), (16, 5), (16, 15))
POLICY = Policy(min_labels=15, group_windows=5, piece_limit=3, fixture_width=32, storage="bf16")


@dataclass(frozen=True, kw_only=True)
class Probe(DFlash2TrainConfig):
    width: int
    depth: int

    def __post_init__(self):
        require(
            type(self.width) is int
            and type(self.depth) is int
            and (self.width, self.depth) in ARMS,
            "unsupported geometry",
        )
        require(
            self.slots == 16
            and self.calibration_sample is None
            and self.updates == 2
            and self.mode in ("fresh", "resume"),
            "fixture only",
        )

    def recipe_hash(self):
        return canonical_identity(
            dict(
                base=super().recipe_hash(),
                width=self.width,
                depth=self.depth,
                probe=sha256_file(Path(__file__)),
                witness=sha256_file(HERE / "witness.py"),
            )
        )


def tensor_pin(items):
    h = hashlib.sha256()
    for k, x in items:
        h.update(str((k, tuple(x.shape), x.dtype)).encode())
        h.update(x.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def setup(corpus, width, depth, parent=None):
    cfg = Probe(
        OUT,
        2,
        slots=16,
        width=width,
        depth=depth,
        head_rows=7,
        telemetry=False,
        mode="resume" if parent else "fresh",
        parent=parent,
    )
    model = tiny_model()
    assert model.block(width) == width and model.geometry.slots == 16
    assert all(t.device.type == "cpu" for t in model.state_dict().values())
    model.source_sha256 = tensor_pin(model.named_parameters())
    model.target_tables_sha256 = tensor_pin(model.named_buffers())
    return corpus.trainer(model, cfg)


def identity(t):
    return [t.model.source_sha256, t.model.target_tables_sha256, t.corpus.dataset_sha256]


def state(t):
    return trainer_state(t) | dict(
        updates=t.updates,
        age=t.optimizer_age,
        norm=t.last_gradient_norm,
        observed=t.clocks.observed_labels,
        rng=tensor_pin([("rng", torch.get_rng_state())]),
        recipe=t.recipe,
        inputs=identity(t),
    )


def variables(t):
    return torch.cat([p.detach().flatten() for p in t.model.parameters()])


def checked_update(t):
    cfg = t.config
    width, depth = cfg.width, cfg.depth
    assert t.cursor == t.updates < 2 and t.recipe == cfg.recipe_hash()
    assert t.corpus.policy == POLICY and t.model.block(width) == width
    cap, full, limit = t.corpus.sample(t.cursor)
    row = t.corpus.run.rows[0]
    assert cap.category == row.category == "greedy-direct" and cap.windows == full
    assert not cap.fused and not cap.features[full[-1].anchor :].count_nonzero()
    expected = range(
        row.prompt + t.cursor * 5, min(row.prompt + (t.cursor + 1) * 5, row.length - 15)
    )
    assert [w.anchor for w in full] == list(expected)
    assert all(
        len(w.labels) == 15 and w.labels == cap.tokens[w.anchor + 1 : w.anchor + 16] for w in full
    )
    windows = tuple(Window(w.anchor, w.labels[:depth]) for w in full)
    batch = replace(cap, windows=windows)
    watch = Witness(batch, windows, width, depth, limit)
    before = variables(t)
    with watch.watch():
        loss = t.update(batch, windows, width, limit)
    watch.verify(loss, t.last_gradient_norm)
    t.clocks.observed_labels += watch.scored
    t.clocks.dataset_labels += watch.scored
    t.verify_frozen()
    t.verify_finite()
    delta = variables(t) - before
    assert delta.count_nonzero() > 0
    inputs = dict(
        record=cap.record_id,
        starts=watch.starts,
        known=[cap.tokens[a] for a in watch.starts],
        features=tensor_pin([("features", cap.features)]),
        all_tokens=canonical_identity(list(cap.tokens)),
    )
    report = dict(
        loss=loss,
        preclip_norm=t.last_gradient_norm,
        moved=int(delta.count_nonzero()),
        ce_error=abs(loss - sum(watch.reference)),
        dispatch=watch.counts,
        anchors=watch.starts,
        input_pin=canonical_identity(inputs),
        supervision_pin=canonical_identity([watch.targets, watch.weights]),
        gradient_pin=tensor_pin([("gradient", watch.grad)]),
    )
    return report, watch.grad, delta, torch.cat(watch.hidden)


def isolation(model, corpus, width):
    maxima = dict(tokens=0.0, features=0.0, shortened=0.0, hidden_grad=0.0)
    visible, anchor, gradients = [], [], []
    for cursor in range(2):
        cap, windows, _ = corpus.sample(cursor)
        starts = tuple(w.anchor for w in windows)
        x = cap.features.float().requires_grad_()
        y = model.group_hidden(x, cap.tokens, starts, width)
        for i, a in enumerate(starts):
            (grad,) = torch.autograd.grad(y[i, 1:, 0].sum(), x, retain_graph=True)
            gradients.append(float(grad[:a].abs().max()))
            maxima["hidden_grad"] = max(maxima["hidden_grad"], float(grad[a:].abs().max()))
            with torch.no_grad():

                def diff(taps, tokens, ids=starts, index=i, expected=y[i]):
                    h = model.group_hidden(taps, tokens, ids, width)[index]
                    return float((h - expected).abs().max())

                future = cap.tokens[: a + 1] + tuple((v + 1) % 202048 for v in cap.tokens[a + 1 :])
                maxima["tokens"] = max(maxima["tokens"], diff(x, future))
                changed = x.detach().clone()
                changed[a:].fill_(123)
                maxima["features"] = max(maxima["features"], diff(changed, cap.tokens))
                maxima["shortened"] = max(
                    maxima["shortened"], diff(changed[: a + 1], cap.tokens[: a + 1], (a,), 0)
                )
                visible.append(diff(x.detach().clone().zero_(), cap.tokens))
                anchor.append(
                    diff(x, cap.tokens[:a] + ((cap.tokens[a] + 1) % 202048,) + cap.tokens[a + 1 :])
                )
    assert maxima["tokens"] == maxima["features"] == maxima["hidden_grad"] == 0
    assert min(visible) > 0 and min(anchor) > 0 and min(gradients) > 0
    assert maxima["shortened"] < 1e-5, maxima
    return dict(
        maximum=maxima,
        min_visible=min(visible),
        min_anchor=min(anchor),
        min_visible_grad=min(gradients),
    )


def reject(reason, action):
    try:
        action()
    except ValueError as e:
        assert reason in str(e), (reason, str(e))
    else:
        raise AssertionError("accepted " + reason)


def check_guards(corpus):
    reject("complete digest", lambda: SealedRun.open(SYNTH1 / "raw", "0" * 64))
    reject(
        "independent FC", lambda: TrainingCorpus(SealedRun.open(SYNTH1 / "fused", PINS["fused"]))
    )
    model = tiny_model()
    cfg = DFlash2TrainConfig(OUT, 2, slots=16, telemetry=False, head_rows=7)
    for width in (4, 6):
        reject(
            "slots mismatch", lambda width=width: corpus.trainer(model, replace(cfg, slots=width))
        )
    for width, depth in ((4, 5), (8, 3), (16, 0)):
        reject(
            "unsupported geometry",
            lambda width=width, depth=depth: Probe(OUT, 2, slots=16, width=width, depth=depth),
        )
    model.geometry = replace(model.geometry, logit_scale=0.5)
    reject("unscaled assistant", lambda: corpus.trainer(model, cfg))
    model.mask -= 1
    reject("mask or slots", lambda: corpus.trainer(model, cfg))
    print(
        "guards passed: bad seal, unbound fused, stock slots 4/6, unsupported probes, scaled head, bad mask"
    )


def compare(a, b):
    (left, ga, da, ha), (right, gb, db, hb) = a, b
    assert (
        left["input_pin"] == right["input_pin"]
        and left["supervision_pin"] == right["supervision_pin"]
    )
    assert (
        left["loss"] != right["loss"]
        and not torch.equal(ga, gb)
        and not torch.equal(da, db)
        and not torch.equal(ha, hb)
    )
    return dict(
        loss_delta=left["loss"] - right["loss"],
        gradient_l2=float((ga - gb).norm()),
        gradient_cosine=float(torch.cosine_similarity(ga.double(), gb.double(), dim=0)),
        update_l2=float((da - db).norm()),
        hidden_max=float((ha - hb).abs().max()),
    )


def measure(corpus):
    check_guards(corpus)
    reference = {}
    first = {}
    initial = None
    for width, depth in ARMS:
        key = f"{width}/{depth}"
        t = setup(corpus, width, depth)
        if initial is None:
            initial = identity(t)
            print("initial parameters, buffers, corpus", initial)
        assert initial == identity(t)
        if width == depth + 1:
            print("isolation", width, json.dumps(isolation(t.model, corpus, width)))
        first[width, depth] = checked_update(t)
        path = t.save_checkpoint(OUT / f"{width}-{depth}.pt")
        pin = sha256_file(path)
        after_one = state(t)
        second = checked_update(t)[0]
        assert t.cursor == t.optimizer_age == 2 and t.clocks.dataset_labels == 9 * depth
        reference[key] = dict(
            first=first[width, depth][0], second=second, one=after_one, two=state(t), checkpoint=pin
        )
        print("arm", key, json.dumps(reference[key], sort_keys=True))
        del t
    assert len({x["one"]["recipe"] for x in reference.values()}) == len(ARMS)
    for i in ("first", "second"):
        assert len({r[i]["input_pin"] for r in reference.values()}) == 1
        for d in (3, 5):
            assert (
                len(
                    {
                        reference[f"{w}/{depth}"][i]["supervision_pin"]
                        for w, depth in ARMS
                        if depth == d
                    }
                )
                == 1
            )
    for width, short, long in [(6, 3, 5), (16, 3, 15), (16, 5, 15)]:
        prefix = first[width, short][3].view(5, short, -1)
        wider = first[width, long][3].view(5, long, -1)
        assert torch.equal(prefix, wider[:, :short])
        assert not torch.equal(first[width, short][1], first[width, long][1])
        print(
            "fixed width", width, "depths", short, long, "common hidden identical, gradients differ"
        )
    for left, right, depth in [(4, 16, 3), (6, 16, 5), (6, 16, 3), (4, 6, 3)]:
        print(
            "first update",
            left,
            "minus",
            right,
            "depth",
            depth,
            json.dumps(compare(first[left, depth], first[right, depth])),
        )
    for width in (4, 6):
        stock = corpus.trainer(
            tiny_model(), DFlash2TrainConfig(OUT, 2, slots=16, head_rows=7, telemetry=False)
        )
        cap, full, limit = corpus.sample(0)
        stock.update(cap, full, width, limit)
        comparison = reference[f"{width}/{width - 1}"]["one"]
        assert (
            stock.last_loss == comparison["loss"]
            and trainer_state(stock)["state_sha256"] == comparison["state_sha256"]
        )
        assert (
            stock.cursor == stock.updates == 1
            and stock.clocks.observed_labels == stock.clocks.dataset_labels == 0
        )
        assert (
            stock.recipe
            == DFlash2TrainConfig(OUT, 2, slots=16, head_rows=7, telemetry=False).recipe_hash()
        )
        print(
            "stock update on 15-label windows",
            width,
            "matches prefix update, actual label clock",
            stock.clocks.dataset_labels,
            "recipe",
            stock.recipe,
        )
        del stock
    plain = corpus.trainer(
        tiny_model(), DFlash2TrainConfig(OUT, 2, slots=16, head_rows=7, telemetry=False)
    )
    for label in ("one", "two"):
        plain.step()
        assert all(reference["16/15"][label][k] == v for k, v in trainer_state(plain).items())
    print("16/15 both updates match stock step()")
    (OUT / "reference.json").write_text(json.dumps(reference))


def restart(corpus):
    reference = json.loads((OUT / "reference.json").read_text())
    for width, depth in ARMS:
        key = f"{width}/{depth}"
        saved = reference[key]
        path = OUT / f"{width}-{depth}.pt"
        assert sha256_file(path) == saved["checkpoint"]
        t = setup(corpus, width, depth, path)
        assert identity(t) == saved["one"]["inputs"]
        torch.rand(10)
        t.restore(path)
        assert state(t) == saved["one"]
        assert checked_update(t)[0] == saved["second"]
        assert state(t) == saved["two"]
        print("restart", key, "exact")
        del t
    path = OUT / "16-3.pt"
    for width, depth in [(4, 3), (6, 3), (16, 5), (16, 15)]:
        t = setup(corpus, width, depth, path)
        before = state(t)
        reject("recipe mismatch", lambda t=t: t.restore(path))
        assert before == state(t)
    t = setup(corpus, 16, 3, path)
    altered = TrainingCorpus(corpus.run, replace(POLICY, min_labels=3))
    reject("dataset mismatch", lambda: altered.trainer(t.model, t.config).restore(path))
    t.model.target_tables_sha256 = "0" * 64
    reject("model identity mismatch", lambda t=t: t.restore(path))
    print(
        "rejects before training: width-only 16->4/6, depth-only 3->5/15, admission, frozen identity"
    )


if __name__ == "__main__":
    assert (
        __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) == 1
    )
    assert OUT.parent == HERE and OUT.name.startswith("tmp.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(123)
    run = SealedRun.open(SYNTH1 / "raw", PINS["raw"])
    run.verify_all()
    print(
        sys.argv[1], "torch", torch.__version__, "seal", run.complete_sha256, "rows", len(run.rows)
    )
    {"measure": measure, "restart": restart}[sys.argv[1]](TrainingCorpus(run, POLICY))
    assert not torch.cuda.is_initialized()
