import argparse
import gc
import hashlib
import math
import random
import shutil
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from bitdraft.config import (
    Grouping,
    Optimization,
    Sample,
    Schedule,
    TrainConfig,
    default_step_sizes,
)
from bitdraft.io import canonical_json, file_ref, read_json, sha256_file, write_json
from bitdraft.model import calibration
from bitdraft.model.w1m import Geometry, bound_latents
from bitdraft.model.weights import load_w1m
from bitdraft.train.dataset import TrainingCorpus
from bitdraft.train.trainer import Trainer
from experiments.broad_eval import (
    ART,
    DATA,
    ROOT,
    STOCK,
    TARGET,
    compact,
    dev_load,
    diagnose,
    summarize,
)
from experiments.broad_speed import _hash_tensors, fast_calibration, fast_updates, verify_adam

GIB = 1024**3
OLD = ART / "overnight-1226"
SOURCE = OLD / "sources/bf16/qwen35-4b-dflash-bf16.gguf"
VOCAB = OLD / "screen/head.gguf"
SAMPLE = Sample(32, 8, 31701)
GEOM = Geometry()
CTRL = Grouping(max_windows=32, activation_bytes=2 * GIB, device_bytes=15 * GIB)
GROUP = Grouping(
    max_windows=32, activation_bytes=3 * GIB, device_bytes=15 * GIB, logical_windows=58
)
ARMS = (
    "A",
    "B",
    "C",
    "D",
    "min3",
    "tails",
    "half",
    "large",
    "large14",
    "large2",
    "early",
    "steep",
    "reach",
    "miss",
    "split",
    "split50",
    "down",
    "downstrong",
    "gate",
    "gatestrong",
    "jointgain",
    "gatecomp",
    "downcomp",
    "mix",
    "mixcontrol",
    "tailmatch",
    "tailcontrol",
    "stride",
    "packed",
    "balanced",
)


def split(members, n):
    return [members[i * len(members) // n : (i + 1) * len(members) // n] for i in range(n)]


def plan(corpus, name, seed, partner=None):
    narrow = [[i for i, n in enumerate(r.label_lengths) if n >= 15] for r in corpus.rows]
    wide = [[i for i, n in enumerate(r.label_lengths) if n >= 3] for r in corpus.rows]
    assert all(len(s) == len(set(s)) for s in wide)
    rng = random.Random(seed)
    reroll = random.Random(seed + 17000)
    slots = []
    counts = []
    new = []
    for r, ids, pool in zip(corpus.rows, narrow, wide, strict=True):
        sample = set(reroll.sample(pool, len(ids)))
        extra = list(sorted(sample - set(ids)))
        reroll.shuffle(extra)
        new.append({i: (i if i in sample else extra.pop()) for i in ids})
        assert not extra and len(set(new[-1].values())) == len(ids)
        if name in ("min3", "large", "large14", "large2", "half", "packed", "stride"):
            ids = pool.copy()
        elif name in ("mix", "mixcontrol"):
            other = partner.rows[len(slots)]
            assert other.category == r.category
            common = min(len(ids), sum(n >= 15 for n in other.label_lengths))
            ids = sorted(random.Random(seed + len(slots)).sample(ids, common))
        elif name in ("tailmatch", "tailcontrol"):
            draw = random.Random(seed + len(slots))
            if name == "tailmatch":
                ids = sorted(draw.sample(range(len(r.anchors)), len(pool)))
            else:
                ids = pool.copy()
        elif name == "tails":
            ids = list(range(len(r.anchors)))
        else:
            ids = ids.copy()
        if not ids:
            counts.append(0)
            slots.append([])
            continue
        max_anchor = r.anchors[ids[-1]]
        limit = CTRL.windows(GEOM, max_anchor, 4) if name in ("A", "B", "C", "D") else 58
        if name in ("half", "large", "large14", "large2", "packed", "stride"):
            limit = 116
        rng.shuffle(ids)
        if name == "stride":
            offset = random.Random(seed + len(slots)).randrange(3)
            ids.sort(key=lambda i: ((r.anchors[i] - offset) % 3, r.anchors[i]))
        counts.append(math.ceil(len(ids) / limit))
        slots.append(ids)
    if name in ("C", "D"):
        import heapq

        total = sum(counts)
        counts = [int(bool(k)) for k in counts]
        heap = [(-len(ids), i) for i, ids in enumerate(slots) if ids]
        heapq.heapify(heap)
        for _ in range(total - sum(counts)):
            _, i = heapq.heappop(heap)
            counts[i] += 1
            heapq.heappush(heap, (-len(slots[i]) / counts[i], i))
    groups = [(i, sorted(part)) for i, ids in enumerate(slots) for part in split(ids, counts[i])]
    rng.shuffle(groups)
    if name in ("B", "D"):
        groups = [(i, sorted(new[i][j] for j in ids)) for i, ids in groups]
    if name == "half":
        groups = [(i, part) for i, ids in groups for part in split(ids, min(2, len(ids)))]
    want = sum(map(len, slots))
    assert (
        sum(len(ids) for i, ids in groups)
        == len({(i, j) for i, ids in groups for j in ids})
        == want
    )
    return groups


def describe(corpus, groups):
    steps = Counter()
    exposures = Counter()
    labels = Counter()
    visits = Counter()
    positions = set()
    count = 0
    for i, ids in groups:
        r = corpus.rows[i]
        steps[r.identity] += 1
        exposures[r.category] += len(ids)
        count += len(ids)
        for j in ids:
            n = min(3, r.label_lengths[j])
            labels[n] += n
            for k in range(n):
                positions.add((i, r.anchors[j] + k))
                visits[k] += 1
    return dict(
        updates=len(groups),
        windows=count,
        labels=sum(labels.values()),
        visits=visits,
        distinct=len(positions),
        max_steps=max(steps.values()),
        records=len(steps),
        max_group=max(len(g) for _, g in groups),
        categories=exposures,
    )


@torch.no_grad()
def outlier_init(model, selection, kind):
    original = calibration.choose_bound
    stats = {}
    blocks = {
        id(p): (int(name.split(".")[1]), name.split(".")[-1])
        for name, p in model.named_projections()
    }

    def fit(proj, inputs, tables):
        layer, part = blocks[id(proj)]
        initial = original(proj, inputs, tables)
        down = (
            part == "down"
            and layer in (2, 3, 4)
            and kind in ("down", "downstrong", "jointgain", "downcomp")
        )
        gate = (
            part == "gate" and layer < 5 and kind in ("gate", "gatestrong", "jointgain", "gatecomp")
        )
        if not (down or gate):
            return initial
        x = torch.cat(inputs).reshape(-1, inputs[0].shape[-1]).abs()
        err = (x - initial).clamp_min(0).square().sum(0)
        chosen = err.topk(8).indices if down else torch.tensor([0, 850], device=x.device)
        floor = 0.0625 if "strong" in kind else 0.25
        factor = (initial / x[:, chosen].amax(0).clamp_min(1e-8)).clamp(min=floor, max=1)
        proj.log_gain[chosen] = factor.log()
        if kind.endswith("comp"):
            tables = tables / proj.log_gain.exp()
        new = original(proj, inputs, tables)
        stats[f"{layer}.{part}"] = dict(
            ids=chosen.tolist(),
            factor=factor.tolist(),
            before=initial,
            after=new,
            clipped_before=int((x[:, chosen] > initial).sum()),
            clipped_after=int((x[:, chosen] * factor > new).sum()),
            n=x[:, chosen].numel(),
        )
        return new

    original_rows = calibration.fit_rows

    def refit(projection, inputs, source, fit_midpoint):
        if kind.endswith("comp"):
            source = source / projection.log_gain.exp()
        return original_rows(projection, inputs, source, fit_midpoint)

    with (
        patch.object(calibration, "choose_bound", fit),
        patch.object(calibration, "fit_rows", refit),
    ):
        result = calibration.calibrate(model, selection)
    if kind != "base" and not any(min(r["factor"]) < 1 for r in stats.values()):
        raise ValueError("outlier treatment inactive")
    return result, stats


@torch.no_grad()
def init_model(model, cal, kind, source, batched):
    d = ROOT / "init"
    d.mkdir(exist_ok=True)
    selected = calibration.select(cal, SAMPLE)
    digest = hashlib.sha256(
        canonical_json(
            [
                source,
                selected.record,
                cal.dataset_sha256,
                kind,
                batched,
                model.source_sha256,
                model.baseline_sha256,
                model.vocabulary_sha256,
            ]
        )
    ).hexdigest()
    meta = d / (kind + "-" + digest[:14] + ".json")
    started = time.monotonic()
    if meta.exists():
        rec = read_json(meta)
        assert rec["key"] == digest and file_ref(Path(rec["file"]["path"])) == rec["file"]
        data = torch.load(rec["file"]["path"], map_location="cpu", weights_only=True, mmap=True)
        assert data.keys() == dict(model.named_parameters()).keys()
        for name, p in model.named_parameters():
            p.copy_(data[name])
        assert _hash_tensors(model.named_parameters()) == rec["state"]
        print("RESTORED", kind, round(time.monotonic() - started, 2), flush=True)
        return rec
    with fast_calibration() if batched else nullcontext({}) as counters:
        result, stats = outlier_init(model, selected, kind)
    bound_latents(model, 3.0)
    state = _hash_tensors(model.named_parameters())
    dest = meta.with_suffix(".pt")
    torch.save({name: p.detach().cpu() for name, p in model.named_parameters()}, dest)
    rec = dict(
        key=digest,
        calibration=result,
        stats=stats,
        state=state,
        file=file_ref(dest),
        counters=dict(counters),
        seconds=time.monotonic() - started,
    )
    write_json(meta, rec)
    print("INIT", kind, state["sha256"], rec["seconds"], flush=True)
    return rec


class ScreenTrainer(Trainer):
    def _label_tensors(self, windows, size, total_windows):
        rows, labels, weights = super()._label_tensors(windows, size, total_windows)
        if self.policy in ("early", "steep", "reach"):
            assert labels.numel() == 3 * len(windows)
            vec = self.weight_vector
            weights = (vec / vec.sum() / total_windows).repeat(len(windows))
            self.live["label_weights"] += len(windows)
        return rows, labels, weights

    def group_loss(self, capture, windows, slots, total_windows=None):
        if self.policy in ("large", "large14", "large2"):
            parts = split(windows, min(2, len(windows)))
            total = 0
            n = 0
            for part in parts:
                limit = GROUP.windows(GEOM, max(w.anchor for w in part), slots)
                for start in range(0, len(part), limit):
                    piece = part[start : start + limit]
                    total = total + super().group_loss(capture, piece, slots, total_windows)
                    n += 1
                    self.physical.append(len(piece))
            self.pieces += n - 1
            self.split_steps += int(n > 1)
            self.max_pieces = max(n, self.max_pieces)
            return total
        self.physical.append(len(windows))
        if self.policy != "miss":
            return super().group_loss(capture, windows, slots, total_windows)
        assert all(len(w.labels) >= 3 for w in windows)
        hidden = self.model.group_hidden(
            capture.features, capture.tokens, tuple(w.anchor for w in windows), 4, capture.fused
        )
        selected = hidden[:, 1:].reshape(-1, hidden.size(-1))
        head = selected.detach().requires_grad_()
        labels = torch.tensor([w.labels[:3] for w in windows], device=hidden.device)
        total = hidden.new_zeros(())
        with torch.no_grad():
            predictions = torch.cat(
                [self.model.scores(piece).argmax(-1) for piece in head.split(128)]
            )
            hits = predictions.view_as(labels).eq(labels)
            visible = F.pad(hits[:, :2].long().cumprod(1), (1, 0), value=1)
            weights = (0.2 + 0.8 * visible.float()) * self.weight_vector
            weights = (weights / weights.sum(1, keepdim=True) / total_windows).flatten()
            self.live["discounted"] += int((visible == 0).sum())
            self.live["windows"] += labels.shape[0]
        for i in range(0, head.size(0), 128):
            logits = self.model.scores(head[i : i + 128])
            losses = F.cross_entropy(logits, labels.flatten()[i : i + 128], reduction="none")
            loss = (losses * weights[i : i + 128]).sum()
            loss.backward()
            total += loss.detach()
        assert torch.isfinite(total) and head.grad is not None
        selected.backward(head.grad)
        return total


def family_clip(trainer):
    groups = trainer.model.parameter_groups()
    norm = [p for key, values in groups.items() if key in ("scale", "midpoint") for p in values]
    other = [
        p for key, values in groups.items() if key not in ("scale", "midpoint") for p in values
    ]
    frac = 0.5 if trainer.policy == "split50" else 0.90
    original = torch.nn.utils.clip_grad_norm_

    def clip(params, limit, error_if_nonfinite):
        assert (
            limit == 1
            and error_if_nonfinite
            and {id(p) for p in params} == {id(p) for p in norm + other}
        )
        norms = torch.stack(
            [
                original(group, cap**0.5, error_if_nonfinite=True)
                for group, cap in ((norm, frac), (other, 1 - frac))
            ]
        )
        trainer.live["family_clip"] += 1
        trainer.live["row_active"] += int(norms[0] > frac**0.5)
        trainer.live["rest_active"] += int(norms[1] > (1 - frac) ** 0.5)
        return norms.norm()

    return patch.object(torch.nn.utils, "clip_grad_norm_", clip)


def limit_for(corpus, i, ids):
    row = corpus.rows[i]
    return GROUP.windows(GEOM, max(row.anchors[j] for j in ids), 4)


def guard():
    if shutil.disk_usage(ROOT).free < 70 * GIB:
        raise RuntimeError("disk reserve reached")


def arm(model, corpus, cal, dev, name, seed, args, source):
    guard()
    policy = name
    dest = ROOT / args.directory / f"{args.prefix}{name}-{seed}"
    dest.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    if name in ("mix", "mixcontrol"):
        partner_path = args.mix if name == "mixcontrol" else args.corpus
        with TrainingCorpus(
            partner_path,
            seed=seed,
            grouping=GROUP,
            slots=4,
            min_labels=1,
            allow_tails=True,
            verify=True,
        ) as partner:
            groups = plan(corpus, name, seed, partner)
    else:
        groups = plan(corpus, name, seed)
    if name in ("A", "B", "C", "D"):
        paired = plan(corpus, {"A": "B", "B": "A", "C": "D", "D": "C"}[name], seed)
        assert len(paired) == len(groups)
    full_steps = len(groups)
    if args.steps:
        if args.directory == "fits":
            raise ValueError("partial passes require their own diagnostic directory")
        groups = groups[: args.steps]
    shape = describe(corpus, groups)
    print("START", name, seed, shape, flush=True)
    manifest = dest / "plan.json"
    write_json(manifest, dict(ids=[r.identity for r in corpus.rows], groups=groups), indent=None)
    kind = (
        name
        if name in ("down", "downstrong", "gate", "gatestrong", "jointgain", "gatecomp", "downcomp")
        else "base"
    )
    init = init_model(model, cal, kind, source, args.batched)
    n = len(groups)
    rates = default_step_sizes()
    factor = {"large14": 1.4, "large2": 2.0}.get(name, 1.0)
    schedule = Schedule("cosine", int(n * 0.02), 0, n)
    cfg = TrainConfig(
        SOURCE,
        STOCK,
        VOCAB,
        corpus.manifest_path,
        dest,
        seed=seed,
        updates=n,
        grouping=GROUP,
        optimization=Optimization(
            step_sizes={k: v * factor for k, v in rates.items()}, schedule=schedule
        ),
        telemetry=True,
    )
    trainer = ScreenTrainer(model, corpus, cfg)
    trainer.live = Counter()
    trainer.physical = []
    trainer.policy = policy
    vec = torch.exp(
        -torch.arange(3, device="cuda") / {"early": 2.0, "steep": 0.75}.get(policy, 7.0)
    )
    if policy == "reach":
        with torch.no_grad():
            probes = {}
            for i, r in enumerate(cal.rows):
                if r.anchors:
                    cap = cal.load(i)
                    probes[r.identity] = (
                        cap,
                        cap.windows[:: max(1, len(cap.windows) // 16)][:16],
                        r.group,
                    )
            rows = diagnose(model, probes)
            vec = torch.tensor(
                [
                    1.0,
                    *[
                        sum(r["prefix"][k] for r in rows) / sum(r["n"] for r in rows)
                        for k in [0, 1]
                    ],
                ],
                device="cuda",
            )
            write_json(dest / "reach.json", rows)
    trainer.weight_vector = vec
    if name == "reach":
        assert all(vec > 0) and vec[1] < 1
    trainer.recipe = hashlib.sha256(
        canonical_json([cfg.recipe_hash(), name, source, init["key"], file_ref(manifest)])
    ).hexdigest()
    evidence = dict(
        arm=name,
        seed=seed,
        source=source,
        policy=policy,
        shape=shape,
        full_steps=full_steps,
        input=file_ref(corpus.manifest_path),
        plan=file_ref(manifest),
        init=init["key"],
        initial_state=init["state"],
        recipe=trainer.recipe,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        optimizer=cfg.optimization.encode(),
        vec=vec.tolist(),
        training_path=args.fast,
        diag=file_ref(args.dev),
        rows=[],
        times={},
        exposure=[],
    )
    if args.initial:
        evidence["initial"] = diagnose(model, dev)
    peak = 0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    clocks = trainer.clocks
    clip = family_clip(trainer) if policy in ("split", "split50") else nullcontext()
    path = (
        fast_updates(trainer, args.fast == "recompute")
        if args.fast != "reference"
        else nullcontext({})
    )
    with path as counters, clip:
        for k, (i, ids) in enumerate(groups):
            t0 = time.monotonic()
            c = corpus.load(i)
            if k + 1 < len(groups):
                upcoming = corpus.rows[groups[k + 1][0]]
                corpus.cache.prefetch(upcoming.cache_key, upcoming.entry, upcoming.root)
            windows = tuple(c.windows[j] for j in ids)
            assert all(
                w.anchor == corpus.rows[i].anchors[j] for j, w in zip(ids, windows, strict=True)
            )
            if name not in (
                "min3",
                "large",
                "large14",
                "large2",
                "half",
                "B",
                "D",
                "tails",
                "tailmatch",
                "tailcontrol",
                "stride",
                "packed",
            ):
                assert all(len(w.labels) == 15 for w in windows)
            if name not in ("tails", "tailmatch"):
                assert all(len(w.labels) >= 3 for w in windows)
            limit = limit_for(corpus, i, ids)
            if name in ("A", "B", "C", "D"):
                other = paired[k]
                assert i == other[0] and len(ids) == len(other[1])
                limit = min(limit, limit_for(corpus, *other))
            if name in ("large", "large14", "large2"):
                limit = None
            clocks.data_seconds += time.monotonic() - t0
            before = time.monotonic()
            loss = trainer.update(c, windows, 4, limit)
            torch.cuda.synchronize()
            clocks.successful_update_seconds += time.monotonic() - before
            labels = sum(min(3, len(w.labels)) for w in windows)
            clocks.observed_labels += labels
            clocks.dataset_labels += labels
            evidence["exposure"].append(
                [i, len(windows), labels, limit, loss, trainer.last_gradient_norm]
            )
            assert math.isfinite(loss)
            if (k + 1) % 100 == 0 or k + 1 == n:
                guard()
                peak = max(peak, torch.cuda.max_memory_allocated())
                print(
                    "STEP",
                    name,
                    seed,
                    k + 1,
                    n,
                    "loss",
                    round(loss, 4),
                    "label/s",
                    round(clocks.observed_labels / clocks.successful_update_seconds, 1),
                    "peak",
                    round(peak / GIB, 3),
                    flush=True,
                )
            if k + 1 in {max(1, n // 4), n}:
                trainer.verify_finite()
                evidence["rows"].append(
                    dict(step=k + 1, telemetry=trainer.telemetry.snapshot(k + 1, clocks))
                )
    evidence["times"]["loop"] = time.monotonic() - t
    evidence["counters"] = dict(counters)
    evidence["live"] = dict(trainer.live)
    evidence["clocks"] = clocks.encode()
    evidence["peak"] = peak
    evidence["pieces"] = trainer.pieces
    assert trainer.pieces == len(trainer.physical) and sum(trainer.physical) == shape["windows"]
    evidence["physical"] = trainer.physical
    evidence["max_pieces"] = trainer.max_pieces
    evidence["cache_entries"] = args.cache
    evidence["split_steps"] = trainer.split_steps
    assert clocks.observed_labels == shape["labels"] and trainer.updates == n
    if args.fast != "reference":
        assert counters["adam"] == n and counters["tf32_calls"] == trainer.pieces * 18
    if name in ("steep", "reach", "early"):
        assert trainer.live["label_weights"] == shape["windows"]
    if name in ("split", "split50"):
        assert trainer.live["family_clip"] == n
    if name == "miss":
        assert trainer.live["discounted"] > 0
    verify_adam(trainer)
    evidence["verified_adam"] = True
    model.zero_grad(set_to_none=True)
    evidence["final_state"] = _hash_tensors(model.named_parameters())
    if args.checkpoint:
        evidence["checkpoint"] = file_ref(trainer.save_checkpoint())
    del trainer, path, clip
    gc.collect()
    torch.cuda.empty_cache()
    evidence["dev"] = diagnose(model, dev)
    evidence["summary"] = summarize(evidence["dev"])
    evidence["times"]["through_dev"] = time.monotonic() - started
    write_json(dest / "fit.json", evidence)
    if not args.no_export:
        from bitdraft.model.export import export_w1m

        full = dest / "full.gguf"
        evidence["export"] = export_w1m(model, full, {"config_hash": evidence["recipe"]})
        evidence["compact"] = compact(full, dest / "short.gguf")
    evidence["times"]["total"] = time.monotonic() - started
    write_json(dest / "result.json", evidence)
    print("DONE", name, seed, evidence["summary"], evidence["times"], flush=True)


def run(args):
    guard()
    source = {
        str(p): sha256_file(p)
        for p in [
            Path(__file__),
            Path("experiments/broad_speed.py"),
            Path("experiments/broad_eval.py"),
            *sorted(Path("bitdraft").rglob("*.py")),
        ]
    }
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.cuda.set_per_process_memory_fraction(
        15 * GIB / torch.cuda.get_device_properties(0).total_memory
    )
    torch.manual_seed(31701)
    print("LOADING", args, flush=True)
    model = load_w1m(SOURCE, STOCK, VOCAB, latent_multiple=None).cuda()
    GROUP.admit_device(*model.resident_bytes())
    assert model.source_sha256.startswith("18cefa06") and model.vocabulary_sha256.startswith(
        "b8625205"
    )
    raw = {name: p.detach().cpu() for name, p in model.named_parameters()}
    dev = dev_load(args.dev, model)
    print("LOADED", len(dev), flush=True)
    with TrainingCorpus(DATA / "calibration.json", seed=31701, verify=True) as cal:
        approved = read_json(DATA / "split.json")
        assert [r.identity for r in cal.rows] == approved["calibration"]["ids"]
        assert cal.target_sha256 == sha256_file(TARGET)
        for idx, seed in enumerate(args.seeds):
            for name in args.arms if idx % 2 == 0 else list(reversed(args.arms)):
                if (ROOT / args.directory / f"{args.prefix}{name}-{seed}" / "result.json").exists():
                    raise ValueError("existing completed comparison")
                path = args.corpus if name != "mix" else args.mix
                with TrainingCorpus(
                    path,
                    seed=seed,
                    grouping=GROUP,
                    slots=4,
                    min_labels=1,
                    allow_tails=True,
                    verify=True,
                ) as corpus:
                    assert corpus.target_sha256 == cal.target_sha256
                    assert not {r.identity for r in corpus.rows} & (
                        {r.identity for r in cal.rows} | dev.keys()
                    )
                    assert not {r.group for r in corpus.rows} & (
                        {r.group for r in cal.rows} | {v[2] for v in dev.values()}
                    )
                    if path == DATA / "train.json":
                        assert [r.identity for r in corpus.rows] == approved["train"]["ids"]
                    corpus.cache.max_entries = args.cache
                    with torch.no_grad():
                        for key, p in model.named_parameters():
                            p.copy_(raw[key])
                    torch.manual_seed(seed)
                    arm(model, corpus, cal, dev, name, seed, args, source)
                    model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
    print("SCREEN_COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+", choices=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=[8101, 8102])
    p.add_argument("--steps", type=int)
    p.add_argument("--directory", default="fits")
    p.add_argument("--prefix", default="")
    p.add_argument("--initial", action="store_true")
    p.add_argument("--checkpoint", action="store_true")
    p.add_argument("--fast", choices=("reference", "dual", "recompute"), default="reference")
    p.add_argument("--batched", action="store_true")
    p.add_argument("--cache", type=int, default=1)
    p.add_argument("--no-export", action="store_true")
    p.add_argument("--corpus", type=Path, default=DATA / "train.json")
    p.add_argument("--mix", type=Path, default=DATA / "mix/mixed.json")
    p.add_argument("--dev", type=Path, default=DATA / "dev16.json")
    run(p.parse_args())
