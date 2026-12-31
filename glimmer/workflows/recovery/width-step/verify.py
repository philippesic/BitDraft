from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch
from fixed_width import FixedWidthConfig, FixedWidthTrainer, tensor_digest
from sealed_input import PINS, SYNTH1, SealedRun
from test_adapter import tiny_model
from train_input import Policy, TrainingCorpus
from trainer.dflash2_trainer import DFlash2TrainConfig, DFlash2Trainer
from witness import Witness

from bitdraft.data.protection import canonical_identity
from bitdraft.io import sha256_file

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["TMPDIR"]).resolve()
ARMS = ((4, 3), (6, 5), (16, 3), (16, 15))
FULL = Policy(min_labels=15, group_windows=5, piece_limit=3, fixture_width=32, storage="bf16")
TAIL = replace(FULL, min_labels=1, group_windows=17, piece_limit=4)
POLICIES = {"full": FULL, "tail": TAIL}


class StepWitness(Witness):
    def __init__(self, capture, windows, width, depth, piece):
        super().__init__(capture, windows, width, depth, piece or len(windows))
        self.lengths = {w.anchor: min(depth, len(capture.tokens) - 1 - w.anchor) for w in windows}
        assert all(w.labels == capture.tokens[w.anchor + 1 : w.anchor + 16] for w in windows)

    def begin(self, args):
        assert torch.equal(args["features"], self.cap.features)
        self.cap = replace(self.cap, features=args["features"])
        super().begin(args)

    def group(self, result):
        assert result.shape == (len(self.anchors), self.width, 32)
        result.register_hook(self.hidden_backward)
        self.hidden.append(
            torch.cat(
                [
                    h[1 : self.lengths[a] + 1]
                    for a, h in zip(self.anchors, result.detach(), strict=True)
                ]
            )
        )
        self.offset = 0

    def hidden_backward(self, grad):
        nonzero = grad.abs().amax(dim=-1) > 0
        expected = torch.zeros_like(nonzero)
        for i, a in enumerate(self.anchors):
            expected[i, 1 : self.lengths[a] + 1] = True
        assert torch.equal(nonzero, expected)
        self.counts["hidden_backward"] += int(nonzero.sum())

    def labels(self, result):
        rows, labels, weights = result
        indices, self.gold, self.expected = [], [], []
        for i, a in enumerate(self.anchors):
            length = self.lengths[a]
            indices.extend(i * self.width + j for j in range(1, length + 1))
            self.gold.extend(self.cap.tokens[a + 1 : a + length + 1])
            raw = [math.exp(-j / 7) for j in range(length)]
            self.expected.extend(v / sum(raw) / len(self.starts) for v in raw)
        assert rows.tolist() == indices and labels.tolist() == self.gold
        torch.testing.assert_close(weights, torch.tensor(self.expected), atol=2e-8, rtol=0)
        self.weights.extend(weights.tolist())
        self.targets.extend(self.gold)
        self.counts["labels"] += len(labels)

    def verify(self, loss, norm):
        pieces = math.ceil(len(self.starts) / self.piece)
        c = self.counts
        assert c["conv"] == 4 * pieces and c["attend"] == c["pieces"] == pieces
        assert c["embedded"] == len(self.starts) * self.width
        assert (
            c["labels"]
            == c["backward"]
            == c["hidden_backward"]
            == self.scored
            == sum(self.lengths.values())
        )
        assert len(self.reference) == len(self.weights) == len(self.targets) == self.scored
        assert math.isclose(sum(self.weights), 1.0, abs_tol=2e-7)
        assert abs(loss - sum(self.reference)) < 4e-6
        assert math.isclose(float(self.grad.double().norm()), norm, rel_tol=2e-6) and norm > 0


def state(t):
    h = hashlib.sha256()
    for param in t.model.parameters():
        h.update(param.detach().numpy())
        for name, value in sorted(t.optimizer.state.get(param, {}).items()):
            h.update(name.encode())
            h.update(value.numpy().tobytes())
    return dict(
        state_sha256=h.hexdigest(),
        cursor=t.cursor,
        updates=t.updates,
        age=t.optimizer_age,
        loss=t.last_loss,
        norm=t.last_gradient_norm,
        labels=t.clocks.dataset_labels,
        observed=t.clocks.observed_labels,
        pieces=[t.pieces, t.split_steps, t.max_pieces],
        groups=canonical_identity(t.optimizer.state_dict()["param_groups"]),
        rng=tensor_digest([("rng", torch.get_rng_state())]),
        lineage=t.lineage.copy(),
        dataset=t.clocks.dataset,
        recipe=t.recipe,
    )


def config(key, width, depth, parent=None):
    return FixedWidthConfig(
        OUT / key,
        2,
        width=width,
        depth=depth,
        head_rows=7,
        telemetry=False,
        parent=parent,
        mode="resume" if parent else "fresh",
    )


def reference_gradient(t, watch):
    hidden = t.model.group_hidden(
        watch.cap.features, watch.cap.tokens, tuple(watch.starts), watch.width
    )
    terms = []
    for block, a in zip(hidden, watch.starts, strict=True):
        n = watch.lengths[a]
        logits = block[1 : n + 1] @ t.model.lm_head.T
        gold = torch.tensor(watch.cap.tokens[a + 1 : a + n + 1])
        ce = logits.logsumexp(-1) - logits[torch.arange(n), gold]
        raw = torch.exp(-torch.arange(n).float() / 7)
        terms.append((ce * raw).sum() / raw.sum())
    loss = torch.stack(terms).mean()
    grads = torch.autograd.grad(loss, tuple(t.model.parameters()), allow_unused=True)
    return float(loss.detach()), torch.cat([g.flatten() for g in grads if g is not None])


def observe(t, corpus, width, depth, *, train=False, reference=False):
    capture, windows, piece = corpus.sample(t.cursor)
    watch = StepWitness(capture, windows, width, depth, piece)
    if reference:
        expected_loss, expected_grad = reference_gradient(t, watch)
    before = t.clocks.encode()
    prior = t.cursor
    with watch.watch():
        if train:
            outcome = t.train()
            assert outcome["losses"] == [t.last_loss] and outcome["clocks"] == t.clocks.encode()
            assert outcome["checkpoint_sha256"] == sha256_file(Path(outcome["checkpoint"]))
            loss = outcome["losses"][0]
        else:
            loss = t.step()
    assert loss == t.last_loss
    watch.verify(loss, t.last_gradient_norm)
    assert t.cursor == t.updates == t.optimizer_age == prior + 1
    clocks = t.clocks
    assert clocks.data_seconds > before["data_seconds"]
    assert clocks.successful_update_seconds > before["successful_update_seconds"]
    assert clocks.failed_update_seconds == before["failed_update_seconds"] == 0
    assert (
        clocks.observed_labels == clocks.dataset_labels == before["observed_labels"] + watch.scored
    )
    t.verify_frozen()
    t.verify_finite()
    report = dict(
        gradient_pin=tensor_digest([("gradient", watch.grad)]),
        supervision_pin=canonical_identity([watch.targets, watch.weights]),
        dispatch=dict(watch.counts),
        anchors=watch.starts,
        lengths=list(watch.lengths.values()),
        ce_error=abs(loss - sum(watch.reference)),
        state=state(t),
    )
    if reference:
        assert abs(expected_loss - loss) < 4e-6
        relative = float((expected_grad - watch.grad).norm() / expected_grad.norm())
        assert relative < 1e-5, relative
        report["gradient_relative_error"] = relative
    return report


def prior_evidence():
    rows = {}
    for line in (HERE.parent / "width-training/checks.log").read_text().splitlines():
        if line.startswith("arm "):
            _, arm, data = line.split(" ", 2)
            rows[arm] = json.loads(data)
    return rows


def verify_prior(t, prior, step, result):
    label, order = (("one", "first"), ("two", "second"))[step]
    expected = prior[label]
    assert expected["inputs"] == [
        t._initial_parameters,
        t._initial_buffers,
        t.corpus.dataset_sha256,
    ]
    for name, value in expected.items():
        if name not in ("inputs", "recipe"):
            assert result["state"][name] == value, name
    for name in ("anchors", "dispatch", "gradient_pin", "supervision_pin"):
        assert result[name] == prior[order][name], name


def stock_control(corpus, reports):
    t = corpus.trainer(
        tiny_model(), DFlash2TrainConfig(OUT / "stock", 2, slots=16, head_rows=7, telemetry=False)
    )
    assert type(t) is DFlash2Trainer
    for expected in reports:
        actual = observe(t, corpus, 16, 15)
        assert actual["state"].pop("recipe") != expected["state"]["recipe"]
        assert actual["state"] == {k: v for k, v in expected["state"].items() if k != "recipe"}
        for name in ("gradient_pin", "supervision_pin", "dispatch", "anchors", "lengths"):
            assert actual[name] == expected[name]
    print("16/15 exact stock step match on both groups", corpus.policy.min_labels)


def measure(run):
    prior = prior_evidence()
    results = {}
    for name, policy in POLICIES.items():
        corpus = TrainingCorpus(run, policy)
        for width, depth in ARMS:
            key = f"{name}-{width}-{depth}"
            t = FixedWidthTrainer(tiny_model(), corpus, config(key, width, depth))
            first = observe(t, corpus, width, depth)
            path = t.save_checkpoint()
            saved = torch.load(path, weights_only=True, map_location="cpu")
            assert saved["resume_inputs"]["block"] == t.config.block_spec()
            assert saved["geometry"]["slots"] == saved["resume_inputs"]["slots"] == 16
            assert saved["clocks"] == t.clocks.encode() and saved["recipe"] == t.recipe
            second = observe(t, corpus, width, depth, reference=name == "tail")
            assert first["anchors"] + second["anchors"] == list(range(148, 172 - policy.min_labels))
            if name == "full":
                for i, item in enumerate([first, second]):
                    verify_prior(t, prior[f"{width}/{depth}"], i, item)
            else:
                assert second["lengths"] == [min(depth, n) for n in (6, 5, 4, 3, 2, 1)]
            results[key] = dict(
                first=first,
                second=second,
                clocks=saved["clocks"],
                path=str(path),
                sha256=sha256_file(path),
            )
            print(key, json.dumps(dict(first=first, second=second), sort_keys=True))
            del t
        native = results[f"{name}-16-15"]
        stock_control(corpus, [native["first"], native["second"]])
    assert len({r["first"]["state"]["recipe"] for r in results.values()}) == len(ARMS)
    print("full groups match pinned width-training for all four arms and both steps")
    (OUT / "results.json").write_text(json.dumps(results))


def reject(expected, action):
    try:
        action()
    except ValueError as exc:
        assert expected in str(exc), (expected, str(exc))
    else:
        raise AssertionError("accepted " + expected)


def snapshot(t):
    return state(t) | dict(
        clocks=t.clocks.encode(),
        versions=[x._version for x in t.model.parameters()],
        frozen=tensor_digest(t.model.named_buffers()),
        optimizer_states=len(t.optimizer.state),
        ready=t._ready,
    )


def rejections(run, path):
    corpus = TrainingCorpus(run, FULL)
    cfg = config("invalid", 16, 3, path)
    for width, depth in [(4, 3), (6, 3), (16, 5), (16, 15)]:
        t = FixedWidthTrainer(tiny_model(), corpus, replace(cfg, width=width, depth=depth))
        torch.rand(9)
        before = snapshot(t)
        reject("trainer not ready", t.step)
        reject("resume recipe mismatch", lambda t=t: t.restore(path))
        reject("exact resume only", lambda t=t: t.restore(path, "continue"))
        assert before == snapshot(t)
    for policy in [
        replace(FULL, min_labels=3),
        replace(FULL, piece_limit=2),
        replace(FULL, group_windows=6),
    ]:
        t = FixedWidthTrainer(tiny_model(), TrainingCorpus(run, policy), cfg)
        before = snapshot(t)
        reject("dataset mismatch", lambda t=t: t.restore(path))
        assert before == snapshot(t)
    for change in ("model", "frozen", "initial"):
        model = tiny_model()
        with torch.no_grad():
            if change == "model":
                model.target_tables_sha256 = "f" * 64
            elif change == "frozen":
                model.lm_head[0, 0].add_(1)
            else:
                next(model.parameters()).flatten()[0].add_(0.1)
        t = FixedWidthTrainer(model, corpus, cfg)
        before = snapshot(t)
        reject(
            "model identity" if change == "model" else "resume input", lambda t=t: t.restore(path)
        )
        assert before == snapshot(t)
    for field, reason in [
        ("block", "resume input"),
        ("count", "label clocks"),
        ("age", "update counters"),
    ]:
        altered = torch.load(path, weights_only=True, map_location="cpu")
        if field == "block":
            altered["resume_inputs"]["block"]["execution_width"] = 4
        elif field == "count":
            altered["clocks"]["observed_labels"] += 1
        else:
            altered["optimizer_age"] = 0
        changed = OUT / (field + ".pt")
        torch.save(altered, changed)
        t = FixedWidthTrainer(tiny_model(), corpus, replace(cfg, parent=changed))
        before = snapshot(t)
        reject(reason, lambda t=t, changed=changed: t.restore(changed))
        assert before == snapshot(t)
    print(
        "unchanged parameters, versions, Adam, frozen tensors, RNG, clocks and counters on refused resume: width-only 16->4/6, depth-only 3->5/15, continue, admission, pieces, grouping, model identity, frozen data, initial weights, block metadata, labels, age"
    )


def guards(run):
    cfg = config("guard", 4, 3)
    corpus = TrainingCorpus(run, FULL)
    for width, depth in [(1, 1), (17, 3), (4, 4), (6, 0)]:
        reject(
            "width or depth",
            lambda width=width, depth=depth: replace(cfg, width=width, depth=depth),
        )
    reject("integer", lambda: replace(cfg, depth=True))
    reject("capacity", lambda: replace(cfg, slots=4))
    reject(
        "complete digest",
        lambda: FixedWidthTrainer(
            tiny_model(), TrainingCorpus(replace(run, complete_sha256="0" * 64), FULL), cfg
        ),
    )
    reject(
        "independent FC", lambda: TrainingCorpus(SealedRun.open(SYNTH1 / "fused", PINS["fused"]))
    )
    model = tiny_model()
    model.mask -= 1
    reject("mask or slots", lambda: FixedWidthTrainer(model, corpus, cfg))
    model.mask += 1
    model.geometry = replace(model.geometry, logit_scale=0.5)
    reject("unscaled assistant", lambda: FixedWidthTrainer(model, corpus, cfg))
    t = FixedWidthTrainer(tiny_model(), corpus, cfg)
    t.config = replace(cfg, width=16)
    before = snapshot(t)
    reject("recipe changed", t.step)
    assert snapshot(t) == before
    t.config = cfg
    t.model.lm_head[0, 0].add_(1)
    reject("frozen", t.step)
    print(
        "guards passed: capacity, invalid width/depth, bad seal, unbound fused input, mask, score scale, replaced config, frozen mutation"
    )


def accounting(run):
    corpus = TrainingCorpus(run, replace(FULL, group_windows=64, piece_limit=None))
    cfg = FixedWidthConfig(OUT / "telemetry", 3, width=4, depth=3, head_rows=7)
    t = FixedWidthTrainer(tiny_model(), corpus, cfg)
    assert len(corpus) == 2
    outcome = t.train()
    assert t.pieces == t.cursor == t.updates == 3
    assert t.split_steps == 0 and t.max_pieces == 1
    assert t.clocks.dataset_labels == t.clocks.observed_labels == 81
    telemetry = outcome["telemetry"]
    assert telemetry["updates"] == 3
    assert math.isclose(telemetry["labels_per_second"] * t.clocks.successful_update_seconds, 81)
    print("unsplit telemetry exact: 81 labels over three updates, wrapped once")

    t = FixedWidthTrainer(tiny_model(), corpus, cfg)
    with torch.no_grad():
        t.model.output_norm.fill_(float("nan"))
    before = state(t)
    reject("nonfinite loss", t.step)
    assert before == state(t)
    assert t.clocks.successful_update_seconds == 0 and t.clocks.failed_update_seconds > 0
    assert t.clocks.data_seconds > 0 and not t._inside_step
    print("nonfinite loss charged only data and failed time, no labels or optimizer step")


def restart(run):
    results = json.loads((OUT / "results.json").read_text())
    for name, policy in POLICIES.items():
        corpus = TrainingCorpus(run, policy)
        for width, depth in ARMS:
            key = f"{name}-{width}-{depth}"
            record = results[key]
            path = Path(record["path"])
            assert sha256_file(path) == record["sha256"]
            t = FixedWidthTrainer(tiny_model(), corpus, config(key, width, depth, path))
            torch.rand(10)
            t.restore(path)
            assert state(t) == record["first"]["state"]
            assert t.clocks.encode() == record["clocks"]
            result = observe(t, corpus, width, depth, train=True, reference=name == "tail")
            assert result == record["second"]
            assert sha256_file(path) == record["sha256"]
            print(
                "fresh process restore then train() exact",
                key,
                "labels",
                t.clocks.dataset_labels,
                "pieces",
                t.pieces,
            )
            del t
    rejections(run, Path(results["full-16-3"]["path"]))
    guards(run)
    accounting(run)


if __name__ == "__main__":
    assert __debug__ and OUT.parent == HERE and OUT.name.startswith("tmp.")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) == 1
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(123)
    run = SealedRun.open(SYNTH1 / "raw", PINS["raw"])
    print(sys.argv[1], "pid", os.getpid(), "torch", torch.__version__, "raw", run.complete_sha256)
    {"measure": measure, "restart": restart}[sys.argv[1]](run)
    assert not torch.cuda.is_initialized()
