import argparse
import hashlib
import math
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from bitdraft.clock import now
from bitdraft.config import Grouping, Optimization, Sample, Schedule, TrainConfig
from bitdraft.io import canonical_json, read_json, sha256_file, write_json
from bitdraft.model import calibration, w1m
from bitdraft.model.weights import fusion_identity, load_w1m
from bitdraft.train.dataset import TrainingCorpus, load_capture
from bitdraft.train.trainer import Trainer
from bitdraft.wsp.formats import (
    decode_matrix,
    encode_int_group,
    encode_sparse_residuals,
    load_package,
)
from bitdraft.wsp.polish import PolishableMatrix
from experiments.broad_eval import DATA, ROOT, STOCK, dev_load, diagnose, summarize
from experiments.broad_speed import GIB, OLD, TARGET, fast_calibration, fast_updates, verify_adam

PACKAGE = Path("artifacts/wsp-clean/packages/wsp_qat_v2/qatv2_p2_wsp_joint_t2_166")
TABLES = {"attn_k": "key", "attn_q": "query", "attn_v": "value", "attn_output": "output"}


class FixedCodes(PolishableMatrix):
    calls = 0

    def forward(self, value):
        self.calls += int(torch.is_grad_enabled())
        return F.linear(value, self.weight())


def tiny_package(model):
    matrices, tensors = {}, {}
    for i, layer in enumerate(model.blocks):
        for attn, key in TABLES.items():
            weight = getattr(layer, key).operand
            name = f"blk.{i}.{attn}.weight"
            spec, fields = encode_int_group(weight)
            if key != "output":
                spec["addons"] = {"sparse_outliers": True}
                fields.update(encode_sparse_residuals(weight[:, :1] / 32, [0]))
            matrices[name] = spec
            tensors.update({name + "__" + k: v for k, v in fields.items()})
    return {"matrices": matrices}, tensors


@torch.no_grad()
def install(model, manifest, tensors):
    modules = {}
    for i, layer in enumerate(model.blocks):
        for attn, key in TABLES.items():
            name = f"blk.{i}.{attn}.weight"
            prefix = name + "__"
            old = getattr(layer, key).operand
            spec = manifest["matrices"][name]
            decoded, _ = decode_matrix(spec, tensors, prefix, old, 0, old.device)
            if old.shape != decoded.shape:
                raise ValueError("attention shape changed")
            if key == "value" and i == 0:
                old.copy_(decoded)
            else:
                mod = FixedCodes(spec, tensors, prefix, old.device).to(old.device)
                if not torch.equal(decoded, mod.weight()):
                    raise ValueError("WSP unpack disagreement " + name)
                mod.requires_grad_(False)
                setattr(layer, key, mod)
                modules[name] = mod
    return modules


def wsp_params(modules):
    return [p for mod in modules.values() for p in mod.parameters()]


@torch.no_grad()
def verify_fields(modules, tensors, joint):
    moved = Counter()
    checked = Counter()
    for name, mod in modules.items():
        prefix = name + "__"
        fields = mod.export_tensors(prefix)
        for field, value in fields.items():
            suffix = field.removeprefix(prefix)
            n = int((value != tensors[field]).sum())
            if n and (not joint or suffix not in ("scale", "zero", "sparse_vals")):
                raise ValueError("fixed WSP fields changed " + field)
            checked[suffix] += value.numel()
            moved[suffix] += n
        ref = mod.qcodes
        decoded, _ = decode_matrix(mod.spec, fields, prefix, ref, 0, ref.device)
        if not torch.equal(decoded, mod.weight()):
            raise ValueError("trained WSP unpack disagreement " + name)
    if joint and not all(moved[key] > 0 for key in ("scale", "zero", "sparse_vals")):
        raise ValueError("one or more parameter families never reached packed weights")
    return {"changed": dict(moved), "checked": dict(checked), "roundtrips": len(modules)}


def grad_norms(trainer, modules, joint):
    groups = {"sign": [p.latent_sign for _, p in trainer.model.named_projections()]}
    for mod in modules.values():
        for key, value in mod.named_parameters():
            if joint:
                groups.setdefault(key, []).append(value)
            elif value.grad is not None:
                raise RuntimeError("frozen WSP received gradients")
    norms = {}
    for name, values in groups.items():
        if not all(v.grad is not None for v in values):
            raise RuntimeError("missing gradient " + name)
        norm = float(torch.stack([v.grad.norm() for v in values]).norm())
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("zero or nonfinite gradient " + name)
        norms[name] = norm
    return norms


def eval_rows(model, dev):
    rows = diagnose(model, dev)
    summary = summarize(rows)
    for category in ("tools", "agentic"):
        selected = [r for r in rows if r["category"] == category]
        if selected:
            summary[category] = summarize(selected)["all"]
    return {"rows": rows, "summary": summary}


def fit(args, model, corpus, dev, seed, lr, modules, tensors):
    joint = lr > 0
    steps = args.steps
    cfg = TrainConfig(
        args.source,
        args.baseline,
        args.vocabulary,
        args.corpus,
        args.output,
        seed=seed,
        device=model.vocabulary.device.type,
        grouping=corpus.grouping,
        geometry=model.geometry.to_dict(),
        updates=steps,
        telemetry=False,
        optimization=Optimization(schedule=Schedule("cosine", max(1, steps // 50), 0, steps)),
    )
    model.zero_grad(set_to_none=True)
    for module in modules.values():
        module.requires_grad_(False)
        module.calls = 0
    trainer = Trainer(model, corpus, cfg)
    applied = []
    wsp = wsp_params(modules)
    if joint:
        for p in wsp:
            p.requires_grad_(True)
        trainer.optimizer.add_param_group({"name": "norm", "params": wsp, "lr": lr})

        def set_joint_lr(optimizer, *_):
            group = optimizer.param_groups[-1]
            group["lr"] = lr * cfg.optimization.schedule.multiplier(trainer.updates)
            applied.append(group["lr"])

        lr_handle = trainer.optimizer.register_step_pre_hook(set_joint_lr)
    admitted = cfg.grouping.admit_device(*model.resident_bytes())
    if not args.tiny:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    sync = (lambda: None) if args.tiny else torch.cuda.synchronize
    name = "joint" if joint else "frozen" if modules else "ordinary"
    print("ARM", seed, name, lr, admitted, flush=True)
    exposure = hashlib.sha256()
    trace = []
    clocks = {}
    counts = Counter()
    for first, end in ((0, steps // 4), (steps // 4, steps)):
        guard = fast_updates(trainer, recompute=True) if args.fast else nullcontext(Counter())
        with guard as live:
            for i in range(first, end):
                cap, windows, limit = corpus.sample(i)
                exposure.update(
                    canonical_json(
                        [cap.record_id, limit, [[w.anchor, w.labels[:3]] for w in windows]]
                    )
                )
                sync()
                start = now()
                loss = trainer.update(cap, windows, cfg.slots, limit)
                sync()
                seconds = now() - start
                check = i in (0, steps // 4 - 1, steps - 1)
                trace.append(
                    dict(
                        step=i + 1,
                        windows=len(windows),
                        context=windows[-1].anchor,
                        seconds=seconds,
                        loss=loss,
                        norm=trainer.last_gradient_norm,
                        grads=grad_norms(trainer, modules, joint) if check else {},
                    )
                )
                if check or (i + 1) % 16 == 0:
                    print("progress", seed, name, lr, "step", i + 1, loss, flush=True)
        counts.update(live)
        trainer.verify_frozen()
        trainer.verify_finite()
        clocks[str(end)] = eval_rows(model, dev)
        print("DEV", seed, name, lr, end, clocks[str(end)]["summary"], flush=True)
    if joint:
        lr_handle.remove()
    for key, mod in modules.items():
        per_piece = 2 if ".attn_k." in key or ".attn_v." in key else 1
        if mod.calls != trainer.pieces * per_piece:
            raise RuntimeError("unexpected WSP training path count " + key)
    signs = [p.latent_sign for _, p in model.named_projections()]
    if not all(int(trainer.optimizer.state[p]["step"]) == steps for p in signs):
        raise ValueError("optimizer missed a binary FFN step")
    if len(applied) != (steps if joint else 0) or any(r <= 0 for r in applied):
        raise ValueError("WSP learning-rate schedule mismatch")
    if joint and not all(int(trainer.optimizer.state[p]["step"]) == steps for p in wsp):
        raise ValueError("optimizer missed a WSP step")
    if not joint and any(p in trainer.optimizer.state for p in wsp):
        raise RuntimeError("frozen WSP has optimizer state")
    return dict(
        adam_parameters_verified=verify_adam(trainer),
        name=name,
        seed=seed,
        lr=lr,
        wsp_steps=len(applied),
        binary_tables=len(signs),
        max_lr=max(applied, default=0),
        selection=exposure.hexdigest(),
        config=cfg.optimization.encode(),
        steps=steps,
        windows=sum(r["windows"] for r in trace),
        seconds=sum(r["seconds"] for r in trace),
        trace=trace,
        dev=clocks,
        counters=dict(counts),
        pieces=trainer.pieces,
        peak=0 if args.tiny else torch.cuda.max_memory_allocated(),
        reserved=0 if args.tiny else torch.cuda.max_memory_reserved(),
        wsp_calls={key: mod.calls for key, mod in modules.items()},
        fields=verify_fields(modules, tensors, joint),
    )


def tiny(args):
    from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

    geo = tiny_geometry(layers=2)
    inputs = make_tiny_inputs(args.output / "tiny", geometry=geo, records=12)
    args.source, args.baseline, args.vocabulary = inputs.source, inputs.baseline, inputs.vocabulary
    manifest = read_json(inputs.corpus)
    for split, rows in (
        ("corpus", manifest["records"][:8]),
        ("calibration", manifest["records"][8:]),
    ):
        file = write_json(
            args.output / f"{split}.json", dict(manifest, records=rows, expected_train=len(rows))
        )
        setattr(args, split, file)
    args.dev = inputs.dev_corpus
    return geo


def run(args):
    torch.set_num_threads(1 if args.tiny else 4)
    torch.manual_seed(31701)
    geo = tiny(args) if args.tiny else w1m.Geometry()
    device = "cpu" if args.tiny else "cuda"
    if not args.tiny:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.cuda.set_per_process_memory_fraction(
            15 * GIB / torch.cuda.get_device_properties(0).total_memory
        )
    grouping = Grouping(
        logical_windows=32, activation_bytes=int(args.activation_gib * GIB), device_bytes=15 * GIB
    )
    results = {
        "source_sha256": {
            str(path): sha256_file(path)
            for path in (
                Path(__file__),
                Path("experiments/broad_speed.py"),
                Path("experiments/broad_eval.py"),
                Path("bitdraft/wsp/polish.py"),
                Path("bitdraft/wsp/formats.py"),
                Path("bitdraft/model/w1m.py"),
                Path("bitdraft/model/calibration.py"),
                Path("bitdraft/train/dataset.py"),
                Path("bitdraft/train/trainer.py"),
                Path("bitdraft/config.py"),
                args.source,
                args.baseline,
                args.vocabulary,
                args.corpus,
                args.dev,
                args.calibration,
            )
        },
        "torch": str(torch.__version__),
        "gpu": device if args.tiny else torch.cuda.get_device_name(),
        "fast": args.fast,
        "grouping": grouping.encode(),
        "runs": [],
    }
    print("Loading source", flush=True)
    model = load_w1m(
        args.source, args.baseline, args.vocabulary, geometry=geo, latent_multiple=None
    ).to(device)
    fusion = fusion_identity(model.fusion.operand)
    results["fusion"] = fusion
    with TrainingCorpus(args.calibration, shape=geo, verify=True) as cal:
        cal_ids = {row.identity for row in cal.rows}
        cal_groups = {row.group for row in cal.rows}
        if not args.tiny and (cal.target_sha256 != TARGET or cal.fusion_sha256 != fusion):
            raise ValueError("wrong calibration target or FC")
        selection = calibration.select(cal, Sample(32, 8, 31701))
        print("Calibrating", selection.record["windows"], flush=True)
        guard = fast_calibration() if args.batched else nullcontext(Counter())
        with guard as counts:
            results["calibration"] = calibration.calibrate(model, selection)
        results["calibration_counts"] = dict(counts)
    del selection
    w1m.bound_latents(model, 3.0)
    if args.tiny:
        row = read_json(args.dev)["records"][0]
        cap = load_capture(row, args.dev.parent, hidden=geo.hidden, verify=True, min_labels=3)
        dev = {cap.record_id: (cap, list(cap.windows[:4]), row["group"])}
        manifest, tensors = tiny_package(model)
    else:
        dev = dev_load(args.dev, model)
        if not dev or any(
            not cap.fused or cap.fusion_sha256 != fusion for cap, _, _ in dev.values()
        ):
            raise ValueError("expected DEV with same pre-fused FC")
        manifest, tensors = load_package(PACKAGE)
        results["package"] = sha256_file(PACKAGE / "manifest.json")
    params = [(p, p.detach().cpu().clone()) for p in model.parameters()]
    modules = {}
    plans = {}
    starts = {}
    for use_wsp in [False, True] if args.ordinary else [True]:
        if use_wsp:
            modules = install(model, manifest, tensors)
            results["wsp_scalars"] = sum(p.numel() for p in wsp_params(modules))
            params.extend((p, p.detach().cpu().clone()) for p in wsp_params(modules))
            print("Installed WSP", len(modules), results["wsp_scalars"], flush=True)
        for seed in (8101, 8102):
            with TrainingCorpus(
                args.corpus, shape=geo, seed=seed, grouping=grouping, verify=True
            ) as corpus:
                if not args.tiny and (
                    corpus.target_sha256 != TARGET or corpus.fusion_sha256 != fusion
                ):
                    raise ValueError("wrong train target or FC")
                if {r.identity for r in corpus.rows} & (cal_ids | set(dev)) or cal_ids & set(dev):
                    raise ValueError("overlapping captures")
                dev_groups = {group for _, _, group in dev.values()}
                if {r.group for r in corpus.rows} & (
                    cal_groups | dev_groups
                ) or cal_groups & dev_groups:
                    raise ValueError("overlapping capture groups")
                if any(n != 15 for row in corpus.rows for n in row.label_lengths):
                    raise ValueError("full15 admission required")
                if corpus.groups_per_pass < args.steps:
                    raise ValueError("repeating training pass refused")
                rates = [0.0, *args.rates] if use_wsp else [0.0]
                if seed == 8102:
                    rates.reverse()
                for lr in rates:
                    with torch.no_grad():
                        for p, initial in params:
                            p.copy_(initial)
                    report = fit(args, model, corpus, dev, seed, lr, modules, tensors)
                    if plans.setdefault(seed, report["selection"]) != report["selection"]:
                        raise RuntimeError("arm exposure mismatch")
                    first = report["trace"][0]["loss"]
                    if starts.setdefault((seed, use_wsp), first) != first:
                        raise RuntimeError("unmatched starting loss")
                    results["runs"].append(report)
                    write_json(args.output / "joint.json", results)
    results["complete"] = True
    write_json(args.output / "joint.json", results)
    print("JOINT_COMPLETE", len(results["runs"]), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT / "joint/gpu1")
    p.add_argument("--source", type=Path, default=OLD / "sources/bf16/qwen35-4b-dflash-bf16.gguf")
    p.add_argument("--baseline", type=Path, default=STOCK)
    p.add_argument("--vocabulary", type=Path, default=OLD / "screen/head.gguf")
    p.add_argument("--corpus", type=Path, default=DATA / "train.json")
    p.add_argument("--calibration", type=Path, default=DATA / "calibration.json")
    p.add_argument("--dev", type=Path, default=DATA / "dev16.json")
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--batched", action="store_true")
    p.add_argument("--ordinary", action="store_true")
    p.add_argument("--activation-gib", type=float, default=2.5)
    p.add_argument("--rates", type=float, nargs="+", default=[1e-5, 3e-5, 1e-4])
    args = p.parse_args()
    if not 4 <= args.steps or any(r <= 0 or not math.isfinite(r) for r in args.rates):
        p.error("invalid screen length or step size")
    args.output.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()
