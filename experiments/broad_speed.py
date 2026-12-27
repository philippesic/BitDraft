import argparse
import hashlib
import math
import os
import shutil
import tempfile
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.autograd.graph import saved_tensors_hooks

from bitdraft.clock import now
from bitdraft.config import Grouping, Optimization, Sample, Schedule, TrainConfig
from bitdraft.io import canonical_json, sha256_file, write_json
from bitdraft.model import calibration, w1m
from bitdraft.model.weights import load_w1m
from bitdraft.train.dataset import TrainingCorpus
from bitdraft.train.trainer import Trainer

GIB = 1024**3
ART = Path("artifacts/broad-1227/speed")
OLD = Path("artifacts/overnight-1226")
TARGET = "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"


@contextmanager
def fast_calibration():
    counts = Counter()

    @torch.no_grad()
    def batched(projection, inputs, tables):
        gained = torch.cat(inputs).float() * projection.log_gain.exp()
        peak = float(gained.abs().max())
        if not math.isfinite(peak) or peak <= 0:
            raise ValueError("invalid calibration range")
        n = calibration.BOUND_CANDIDATES
        candidates = [
            peak * math.pow(10.0, calibration.BOUND_DECADES * (i / n - 1.0)) for i in range(n + 1)
        ]
        bounds = gained.new_tensor(candidates).reshape(-1, 1, 1)
        maximum = projection.maximum
        rows = gained.shape[0]
        batch = max(1, min(32, 8_000_000 // (rows * max(tables.shape))))
        errors = []
        for bound in bounds.split(batch):
            counts["batches"] += 1
            clipped = torch.maximum(torch.minimum(gained, bound), -bound)
            rounded = (clipped * (maximum / bound)).round().clamp(-maximum, maximum)
            delta = rounded * (bound / maximum) - gained
            projected = F.linear(delta, tables)
            errors.append(projected.double().square().sum((1, 2)))
        all_errors = torch.cat(errors)
        if not bool(torch.isfinite(all_errors).all()):
            raise ValueError("nonfinite calibration error")
        counts["grids"] += 1
        counts["bounds"] += len(candidates)
        return candidates[int(all_errors.argmin())]

    with patch.object(calibration, "choose_bound", batched):
        yield counts


def _remat_linear(inputs, signs, master, counts):
    key = signs.data_ptr()
    expected = signs.t().shape, signs.t().stride()

    def pack(value):
        replace = value.data_ptr() == key
        if replace:
            if (value.shape, value.stride()) != expected or value.dtype != torch.float32:
                raise ValueError("unexpected sign operand")
            counts["packs"] += 1
            value = master
        return replace, value.detach(), value._version

    def unpack(payload):
        replace, tensor, version = payload
        if tensor._version != version:
            raise ValueError("rematerialized operand changed")
        if replace:
            counts["recomputed"] += 1
            return torch.where(tensor >= 0, 1.0, -1.0).t()
        return tensor

    with saved_tensors_hooks(pack, unpack):
        return F.linear(inputs, signs)


def bounded(trainer):
    if trainer.config.optimization.latent_multiple is None or trainer.model.plain:
        raise ValueError("bounded binary trainer required")
    projections = [p for _, p in trainer.model.named_projections()]
    if not projections or any(
        p.latent_sign.dtype != torch.float32 or p.maximum * p.latent_sign.shape[1] >= 2**24
        for p in projections
    ):
        raise ValueError("unsupported projection")
    with torch.no_grad():
        good = torch.stack([p.latent_sign.abs().amax() <= 1 for p in projections])
        if not bool(good.all()):
            raise ValueError("sign master outside [-1,1]")
    return projections


@contextmanager
def fast_updates(trainer, recompute=False, tensor_dot=True):
    counts = Counter()
    checks = []
    projections = bounded(trainer)
    versions = {id(p): (p.latent_sign, p.latent_sign._version) for p in projections}

    class BoundedSign(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            counts["sign"] += 1
            return torch.where(value >= 0, 1.0, -1.0)

        @staticmethod
        def backward(ctx, grad):
            counts["straight_through"] += 1
            return grad

    def cache(value):
        rounded = value.half().float()
        checks.append(torch.isfinite(rounded).all())
        counts["cache"] += 1
        return value + (rounded - value).detach()

    def quantize(p, value):
        gained = value.float() * p.log_gain.exp()
        bound = p.log_clip.exp()
        checks.extend(
            (torch.isfinite(gained).all(), torch.isfinite(bound).all() & (bound > 0).all())
        )
        maximum = p.maximum
        clipped = torch.maximum(torch.minimum(gained, bound), -bound)
        normalized = clipped * (maximum / bound)
        rounded = normalized.round().clamp(-maximum, maximum)
        if p.statistics is not None:
            with torch.no_grad():
                stats = torch.stack(((gained.abs() > bound).sum(), (rounded == 0).sum()))
                p.statistics.add_(stats.to(p.statistics.dtype))
                p.observed += gained.numel()
        return normalized + (rounded - normalized).detach(), bound / maximum

    def forward(p, value):
        master, version = versions[id(p)]
        if master is not p.latent_sign or version != master._version:
            raise ValueError("sign master changed outside update")
        if p.recorded is not None:
            p.recorded.append(value.detach())
        codes, step = quantize(p, value)
        scale = p.scale.clamp_min(0)
        signs = BoundedSign.apply(master)
        with torch.no_grad():
            if tensor_dot and codes.is_cuda:
                matmul = torch.backends.cuda.matmul
                previous = matmul.fp32_precision
                if previous != "ieee":
                    raise ValueError("reference arithmetic required for surrogate")
                matmul.fp32_precision = "tf32"
                try:
                    if matmul.fp32_precision != "tf32":
                        raise ValueError("TF32 not enabled")
                    dot = F.linear(codes, signs)
                    counts["tf32_calls"] += 1
                finally:
                    matmul.fp32_precision = previous
            else:
                dot = F.linear(codes, signs)
            native = (dot * scale) * step + (codes.sum(-1, keepdim=True) * step) * p.midpoint
        values = codes * step
        product = (
            _remat_linear(values, signs, master, counts) if recompute else F.linear(values, signs)
        )
        surrogate = product * scale + values.sum(-1, keepdim=True) * p.midpoint
        return native + (surrogate - surrogate.detach())

    def verify(*_):
        if not checks or not bool(torch.stack(checks).all()):
            raise ValueError("deferred check failed")
        counts["checks"] += len(checks)
        counts["adam"] += 1
        checks.clear()

    original_clamp = w1m.clamp_latents

    def clamp(model):
        if model is not trainer.model:
            raise ValueError("unexpected clamp owner")
        original_clamp(model)
        for p in projections:
            versions[id(p)] = (p.latent_sign, p.latent_sign._version)
        counts["clamps"] += 1

    with (
        patch.object(w1m, "cache_storage", cache),
        patch.object(w1m.Projection, "forward", forward),
        patch("bitdraft.train.trainer.clamp_latents", clamp),
        trainer.optimizer.register_step_pre_hook(verify),
    ):
        yield counts


def _hash_tensors(items):
    sha = hashlib.sha256()
    size = 0
    for name, value in items:
        t = value.detach().cpu().contiguous()
        sha.update(canonical_json([name, list(t.shape), str(t.dtype)]))
        sha.update(memoryview(t.numpy()).cast("B"))
        size += t.numel()
    return {"elements": size, "sha256": sha.hexdigest()}


@torch.no_grad()
def verify_adam(trainer):
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    if set(params) != set(trainer.optimizer.state):
        raise ValueError("optimizer parameter coverage mismatch")
    checks = []
    for p in params:
        state = trainer.optimizer.state[p]
        if p.grad is None or any(state[k].shape != p.shape for k in ("exp_avg", "exp_avg_sq")):
            raise ValueError("optimizer state shape or gradient mismatch")
        checks.extend(
            (
                torch.isfinite(p.grad).all(),
                torch.isfinite(state["exp_avg"]).all(),
                torch.isfinite(state["exp_avg_sq"]).all(),
                state["exp_avg_sq"].amin() >= 0,
                state["step"].to(p.device) == trainer.updates,
            )
        )
    if not bool(torch.stack(checks).all()):
        raise ValueError("invalid gradient, moments or Adam step count")
    return len(params)


def snapshot(trainer):
    params = list(trainer.model.named_parameters())
    return {
        "adam_parameters_verified": verify_adam(trainer),
        "weights": _hash_tensors(params),
        "grad": _hash_tensors((n, p.grad) for n, p in params if p.requires_grad),
        "optimizer": _hash_tensors(
            (n + "." + k, t)
            for n, p in params
            for k, t in sorted(trainer.optimizer.state[p].items())
        ),
        "steps": trainer.updates,
        "cursor": trainer.cursor,
        "last_loss": trainer.last_loss,
        "norm": trainer.last_gradient_norm,
    }


def negative_checks(trainer, sample):
    p = trainer.model.named_projections()[0][1]
    master = p.latent_sign
    rejected = []
    with torch.no_grad():
        prior = master[0, 0].clone()
        master[0, 0] = 2.0
        try:
            bounded(trainer)
        except ValueError as exc:
            if "outside" not in str(exc):
                raise
            rejected.append("bounds")
        finally:
            master[0, 0] = prior
    x = torch.ones((1, 4), requires_grad=True)
    w = torch.ones((4, 4), requires_grad=True)
    z = _remat_linear(x, torch.sign(w), w, Counter())
    with torch.no_grad():
        w[0, 0] *= -1
    try:
        z.sum().backward()
    except ValueError as exc:
        if "operand changed" not in str(exc):
            raise
        rejected.append("mutation")
    capture, windows, limit = sample
    before = trainer.updates
    with fast_updates(trainer) as counters:
        w1m.cache_storage(torch.tensor([1e10], device=master.device))
        try:
            trainer.update(capture, windows, 4, limit)
        except ValueError as exc:
            if "deferred check failed" not in str(exc):
                raise
            rejected.append("overflow")
        if counters["adam"] or trainer.updates != before:
            raise RuntimeError("failed update advanced")
    trainer.optimizer.zero_grad(set_to_none=True)
    if len(rejected) != 3:
        raise RuntimeError("negative control not rejected")
    return rejected


def workload(corpus, steps, tiny):
    eligible = [i for i, row in enumerate(corpus.rows) if row.anchors]
    order = sorted(eligible, key=lambda i: corpus.rows[i].anchors[-1])
    full = [i for i in order if len(corpus.rows[i].anchors) >= 116] or order
    middle = full[len(full) // 2]
    short = full[len(full) // 5]
    base = [
        (short, 58),
        (middle, 116),
        (order[-1], 58),
        (order[-1], 116),
        (short, 116),
        (middle, 58),
        (full[-1], 116),
    ]
    for step in range(steps):
        idx, count = base[step % len(base)]
        capture = corpus.load(idx)
        n = min(count, len(capture.windows))
        windows = capture.windows[-n:]
        limit = corpus.grouping.windows(corpus.shape, windows[-1].anchor, 4)
        if tiny or step % len(base) == 0:
            limit = max(1, min(limit, n // 2))
        yield capture, windows, limit


def calibrator_check(model, selection, sync, tiny):
    parameters = [
        (v, v.detach().clone())
        for _, p in model.named_projections()
        for v in (p.log_clip, p.scale, p.midpoint)
    ]
    results = []
    for name in (
        ("reference", "batch", "batch", "reference") if not tiny else ("reference", "batch")
    ):
        with torch.no_grad():
            for value, old in parameters:
                value.copy_(old)
        with fast_calibration() if name == "batch" else nullcontext(Counter()) as counters:
            sync()
            start = now()
            record = calibration.calibrate(model, selection)
            sync()
            elapsed = now() - start
        results.append(
            dict(
                name=name, seconds=elapsed, counters=dict(counters), digest=record["values_sha256"]
            )
        )
        print("calibrate", results[-1], flush=True)
    return {
        "trials": results,
        "matching": len({r["digest"] for r in results}) == 1,
        "sample": selection.record,
    }


def check_run(model, corpus, cfg, args, output, sync, tiny):
    baseline = [p.detach().cpu().clone() for p in model.parameters()]
    count = len(model.named_projections())
    modes = ["reference", "dual", "recompute"]
    if not tiny and not args.single:
        modes.extend(["recompute", "dual", "reference"])
    runs = output["runs"] = []
    for trial, mode in enumerate(modes):
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, original in zip(model.parameters(), baseline, strict=True):
                p.copy_(original)
        trainer = Trainer(model, corpus, cfg)
        counters = Counter()
        data = []
        print("start", mode, "trial", trial, flush=True)
        if not tiny:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        samples = workload(corpus, args.steps, tiny)
        ranges = [(0, 2), (2, args.steps)] if trial == 2 and args.restart else [(0, args.steps)]
        for first_step, end in ranges:
            if first_step > 0:
                with tempfile.TemporaryDirectory(dir=args.output) as scratch:
                    ckpt = trainer.save_checkpoint(Path(scratch) / "checkpoint.pt")
                    del trainer
                    model.zero_grad(set_to_none=True)
                    trainer = Trainer(model, corpus, cfg)
                    trainer.restore(ckpt)
                    output["restart"] = {
                        "trial": trial,
                        "after": first_step,
                        "bytes": ckpt.stat().st_size,
                        "cursor": trainer.cursor,
                    }
                    if trainer.cursor != first_step:
                        raise RuntimeError("checkpoint cursor changed")
            handler = (
                fast_updates(trainer, mode == "recompute")
                if mode != "reference"
                else nullcontext(Counter())
            )
            with handler as live:
                for i in range(first_step, end):
                    cap, windows, limit = next(samples)
                    sync()
                    start = now()
                    loss = trainer.update(cap, windows, 4, limit)
                    sync()
                    elapsed = now() - start
                    line = dict(
                        step=i + 1,
                        record=cap.record_id,
                        windows=len(windows),
                        limit=limit,
                        first=windows[0].anchor,
                        last=windows[-1].anchor,
                        seconds=elapsed,
                        loss=loss,
                        labels=sum(min(3, len(w.labels)) for w in windows),
                        norm=trainer.last_gradient_norm,
                        peak=0 if tiny else torch.cuda.max_memory_allocated(),
                        reserved=0 if tiny else torch.cuda.max_memory_reserved(),
                    )
                    data.append(line)
                    print(
                        mode,
                        "step",
                        i + 1,
                        "pieces",
                        math.ceil(len(windows) / limit),
                        "peak",
                        round(line["peak"] / GIB, 3),
                        "s",
                        round(elapsed, 4),
                        flush=True,
                    )
            counters.update(live)
        expected = count * sum(math.ceil(row["windows"] / row["limit"]) for row in data)
        if mode != "reference":
            if not (
                counters["sign"] == counters["straight_through"] == expected
                and counters["adam"] == counters["clamps"] == args.steps
                and counters["tf32_calls"] == (0 if tiny else expected)
                and counters["recomputed"] == (expected if mode == "recompute" else 0)
            ):
                raise RuntimeError(("mismatched path counters", counters, expected))
        elif counters:
            raise RuntimeError("control entered experimental path")
        trainer.verify_finite()
        digest = snapshot(trainer)
        same = not runs or runs[0]["digest"] == digest
        same_trace = not runs or all(
            all(
                a[k] == b[k]
                for k in ("record", "first", "last", "loss", "norm", "limit", "windows")
            )
            for a, b in zip(runs[0]["steps"], data, strict=True)
        )
        runs.append(
            dict(
                mode=mode,
                counters=dict(counters),
                steps=data,
                digest=digest,
                matching=same and same_trace,
                seconds=sum(x["seconds"] for x in data[2:]),
            )
        )
        print("summary", trial, mode, same, same_trace, runs[-1]["seconds"], flush=True)
        if trial == 0:
            output["rejected"] = negative_checks(trainer, next(workload(corpus, 1, tiny)))
        write_json(args.output / "speed.json", output)
        del trainer


def run(args):
    tiny = args.tiny
    device = "cpu" if tiny else "cuda"
    torch.set_num_threads(1 if tiny else 4)
    torch.manual_seed(8101)
    sync = (lambda: None) if tiny else torch.cuda.synchronize
    geometry = w1m.Geometry()
    grouping = Grouping(
        max_windows=32,
        logical_windows=116,
        device_bytes=15 * GIB,
        activation_bytes=int(args.activation_gib * GIB),
    )
    if tiny:
        from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

        geometry = tiny_geometry(layers=2)
        inputs = make_tiny_inputs(args.output / "tiny", geometry=geometry, records=6)
        args.corpus = args.calibration = inputs.corpus
        args.source, args.baseline, args.vocabulary = (
            inputs.source,
            inputs.baseline,
            inputs.vocabulary,
        )
    else:
        if args.corpus is None or args.calibration is None:
            raise ValueError("two distinct TRAIN corpora required")
        if shutil.disk_usage(args.output).free < 70 * GIB:
            raise ValueError("preserve 60 GiB disk reserve")
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.cuda.set_per_process_memory_fraction(
            15 * GIB / torch.cuda.get_device_properties(0).total_memory
        )
    cfg = TrainConfig(
        args.source,
        args.baseline,
        args.vocabulary,
        args.corpus,
        args.output,
        device=device,
        grouping=grouping,
        min_labels=3,
        updates=args.steps,
        optimization=Optimization(schedule=Schedule("cosine", 1, 0, args.steps + 2)),
        telemetry=args.telemetry,
        geometry=geometry.to_dict(),
    )
    output = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": "cpu" if tiny else torch.cuda.get_device_name(),
        "seed": cfg.seed,
        "grouping": cfg.grouping.encode(),
        "telemetry": cfg.telemetry,
        "optimization": cfg.optimization.encode(),
        "allocator": os.getenv("PYTORCH_ALLOC_CONF"),
        "source_sha256": {
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                Path("bitdraft/model/w1m.py"),
                Path("bitdraft/train/trainer.py"),
                Path("bitdraft/model/calibration.py"),
                Path("bitdraft/config.py"),
                Path("bitdraft/model/weights.py"),
                Path("bitdraft/train/dataset.py"),
            )
        },
    }
    with (
        TrainingCorpus(
            args.corpus, shape=geometry, grouping=grouping, min_labels=3, verify=True
        ) as corpus,
        TrainingCorpus(args.calibration, shape=geometry, min_labels=15, verify=True) as cal,
    ):
        if not tiny:
            if (
                corpus.target_sha256 != cal.target_sha256
                or cal.target_sha256 != TARGET
                or corpus.fusion_sha256 != cal.fusion_sha256
                or {r.group for r in corpus.rows} & {r.group for r in cal.rows}
                or {r.identity for r in corpus.rows} & {r.identity for r in cal.rows}
            ):
                raise ValueError("training and calibration identities")
        output.update(
            corpus=corpus.dataset_sha256,
            calibration_corpus=cal.dataset_sha256,
            target=corpus.target_sha256,
        )
        selection = calibration.select(cal, Sample(args.sequences, args.windows, cfg.seed))
        print("loading", len(corpus.rows), len(selection.sequences), flush=True)
        start = now()
        model = load_w1m(
            args.source, args.baseline, args.vocabulary, geometry=geometry, latent_multiple=None
        ).to(device)
        sync()
        output.update(
            load_seconds=now() - start,
            source=model.source_sha256,
            baseline=model.baseline_sha256,
            vocabulary=model.vocabulary_sha256,
            resident=grouping.admit_device(*model.resident_bytes()),
        )
        print("loaded", output["load_seconds"], flush=True)
        output["calibration"] = calibrator_check(model, selection, sync, tiny)
        w1m.bound_latents(model, 3.0)
        write_json(args.output / "speed.json", output)
        check_run(model, corpus, cfg, args, output, sync, tiny)
    output["complete"] = True
    write_json(args.output / "speed.json", output)
    print(
        "SPEED_COMPLETE",
        output["calibration"]["matching"],
        all(r["matching"] for r in output["runs"]),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--output", type=Path, default=ART / "gpu")
    ap.add_argument("--source", type=Path, default=OLD / "sources/bf16/qwen35-4b-dflash-bf16.gguf")
    ap.add_argument("--baseline", type=Path, default=Path("artifacts/models/dflash-4b-q4km.gguf"))
    ap.add_argument("--vocabulary", type=Path, default=OLD / "screen/head.gguf")
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--sequences", type=int, default=4)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--activation-gib", type=float, default=3.0)
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--telemetry", action="store_true")
    args = ap.parse_args()
    if not 4 <= args.steps <= 64:
        ap.error("use between 4 and 64 updates")
    args.output.mkdir(exist_ok=False, parents=True)
    run(args)


if __name__ == "__main__":
    main()
