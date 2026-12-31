import gc
import json
import math
import os
import resource
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import cuda
from budget import narrow, MiB
from probe import make_model, memory, inspect_state
from fixed_width import FixedWidthConfig, FixedWidthTrainer, tensor_digest
from sealed_input import SealedRun
from train_input import Policy, TrainingCorpus
from witness import Witness
from bitdraft.io import sha256_file

D = Path(__file__).resolve().parent
DATA = D.parent / "fast-writer/synthetic/mixed01"
PIN = "66726708a3b4282ff2cc327f513ce859292a492bb73546dfdb816a0fafb1ef4e"
CAP = 14080 * MiB
ARMS = [(4, 3), (6, 5), (16, 15)]
clock = time.perf_counter


class Trace(Witness):
    def begin(self, args):
        assert torch.equal(args["features"], self.cap.features)
        assert not args["features"][max(self.starts):].count_nonzero()
        self.cap = replace(self.cap, features=args["features"])
        super().begin(args)

    def embedding(self, args):
        assert args["input"].is_cuda
        super().embedding({"input": args["input"].cpu()})

    def attend(self, args):
        starts = torch.tensor(self.anchors)[:, None]
        pos = starts + torch.arange(self.width)
        low = max(0, min(self.anchors) - 2047)
        keys = torch.arange(low, max(self.anchors))
        assert torch.equal(pos, args["positions"].cpu())
        assert torch.equal(args["allowed"].cpu(), (keys < starts[:, :, None]) & (pos[:, :, None] - keys < 2048))
        assert torch.equal(args["slot_allowed"].cpu(), torch.ones(self.width, self.width, dtype=torch.bool))
        assert args["context"][0].shape[0] == len(keys)
        self.counts["attend"] += 1
        self.context = [low, max(self.anchors)]

    def group(self, result):
        assert result.is_cuda and result.shape == (len(self.starts), self.width, 6656)
        result.register_hook(self.hidden_backward)
        self.hidden.append(result.detach()[:, 1:self.depth+1].flatten(0, 1))

    def labels(self, result):
        super().labels([x.cpu() for x in result])

    def ce(self, args, result):
        x, y = args["input"], args["target"]
        assert x.is_cuda and x.shape == (len(y), 202048)
        lo, hi = self.offset, self.offset + len(y)
        assert y.tolist() == self.gold[lo:hi]
        expected = torch.tensor(self.expected[lo:hi])
        result.register_hook(lambda g: self.backward(g.cpu(), expected))
        self.offset = hi

    def before_clip(self, args):
        assert all(p.grad is not None and p.grad.is_cuda for p in args["self"].model.parameters())

    def verify(self):
        c = self.counts
        assert c["attend"] == 5 and c["conv"] == 20 and c["pieces"] == 1
        assert c["embedded"] == len(self.starts)*self.width
        assert self.scored == self.offset == c["labels"] == c["backward"] == c["hidden_backward"] == len(self.starts)*self.depth
        assert c["head"] == math.ceil(self.scored/128)
        return dict(counts=c, context=self.context, anchors=self.starts, targets=self.targets)


def state(t, grad=False):
    return dict(
        params=tensor_digest(t.model.named_parameters()),
        adam=tensor_digest((n+"."+k, x) for n,p in t.model.named_parameters() for k,x in sorted(t.optimizer.state[p].items())),
        grad=tensor_digest((n,p.grad) for n,p in t.model.named_parameters()) if grad else None,
        rng=tensor_digest([("cpu", torch.get_rng_state()), ("cuda", cuda.get_rng_state())]),
        updates=t.updates, cursor=t.cursor, age=t.optimizer_age, pieces=t.pieces,
        loss=t.last_loss, norm=t.last_gradient_norm, labels=t.clocks.observed_labels,
        dataset_labels=t.clocks.dataset_labels, groups=json.loads(json.dumps(t.optimizer.state_dict()["param_groups"])),
    )


def step(t):
    pos = t.cursor
    labels = t.clocks.observed_labels
    data, update = t.clocks.data_seconds, t.clocks.successful_update_seconds
    cuda.synchronize()
    start = clock()
    loss = t.step()
    cuda.synchronize()
    wall = clock() - start
    count = t.clocks.observed_labels - labels
    n = t.corpus.policy.group_windows if pos else 13
    assert count == n*t.config.depth
    assert t.clocks.observed_labels == t.clocks.dataset_labels
    assert t.cursor == t.updates == t.pieces == t.optimizer_age == pos+1
    assert math.isfinite(loss) and 0 < t.last_gradient_norm < math.inf
    return dict(cursor=pos, labels=count, windows=n, wall=wall, loss=loss, norm=t.last_gradient_norm,
                data=t.clocks.data_seconds-data, update=t.clocks.successful_update_seconds-update)


def stats(t, count):
    b = t.binary_counts.copy()
    assert b["adam"] == b["clamps"] == count
    assert b["tf32_calls"] == b["packs"] == b["recomputed"] == 15 * count
    t.verify_frozen()
    assert t.clocks.dataset_labels == t.corpus.progress(t.cursor)[0]
    return dict(binary=b, clocks=t.clocks.encode(), state=inspect_state(t), memory=memory(),
                retries=cuda.memory_stats()["num_alloc_retries"], free=cuda.mem_get_info()[0])


def run(model, initial, run, arm, policy, kind, work):
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for p, v in zip(model.parameters(), initial, strict=True):
            p.copy_(v)
    gc.collect()
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    cuda.reset_accumulated_memory_stats()
    width, depth = arm
    n = policy.group_windows
    path = work / f"w{width}.pt"
    cfg = FixedWidthConfig(work, 30, width=width, depth=depth, head_rows=128, binary_update="recompute", telemetry=False)
    if kind == "restore":
        cfg = replace(cfg, parent=path, mode="resume")
    print("start", kind, arm, policy, flush=True)
    start = clock()
    t = FixedWidthTrainer(model, TrainingCorpus(run, policy), cfg)
    out = dict(arm=arm, policy=asdict(policy), recipe=t.recipe, binding=t._resume_inputs(), init_s=clock()-start)
    if kind == "restore":
        saved = json.loads(path.with_suffix(".json").read_text())
        assert sha256_file(path) == saved["checkpoint"]
        torch.rand(50)
        torch.rand(50, device="cuda")
        t.restore(path)
        assert state(t) == saved["before"] and t.clocks.encode() == saved["clocks"]
        out.update(checkpoint=saved["checkpoint"], restored=True, step=step(t), after=state(t, True), **stats(t, 1))
        out["exact"] = out["after"] == saved["after"]
        out["differences"] = [k for k in out["after"] if out["after"][k] != saved["after"][k]]
        print("restart", width, out["exact"], out["differences"])
        return out
    if kind == "save":
        out["steps"] = [step(t) for _ in range(3)]
        out.update(before=state(t), clocks=t.clocks.encode())
        t.save_checkpoint(path)
        out.update(checkpoint=sha256_file(path), size=path.stat().st_size, step=step(t), after=state(t, True), counters=stats(t, 4))
        path.with_suffix(".json").write_text(json.dumps(out))
        print("saved", width, out["size"])
        return out
    warm = 1 + 48//n
    total = 192//n
    out["warm"] = [step(t) for _ in range(warm)]
    out["warm_memory"] = memory()
    cuda.reset_peak_memory_stats()
    samples = [step(t) for _ in range(total)]
    out.update(samples=samples, timed=stats(t, warm+total))
    out["labels_s"] = sum(x["labels"] for x in samples)/sum(x["wall"] for x in samples)
    print("timed", width, depth, round(out["labels_s"],1), memory(), flush=True)
    cap, windows, limit = t.corpus.sample(t.cursor)
    assert limit is None
    trace = Trace(cap, windows, width, depth, n)
    with trace.watch():
        step(t)
    out.update(witness=trace.verify(), final=stats(t, warm+total+1))
    moved = [name for (name,p), v in zip(model.named_parameters(), initial, strict=True)
             if not torch.equal(p.detach().flatten()[:4096].cpu(), v.flatten()[:4096])]
    assert all(name+".latent_sign" in moved for name,_ in model.named_projections())
    out["changed"] = moved
    return out


def cases(kind):
    default = Policy(group_windows=16, reuse_row=True, pinned=True)
    if kind in ("save", "restore"):
        return [(a, default) for a in ARMS[:2]]
    if kind == "main":
        return [(a,default) for a in ARMS + [(16,3),(16,5)]]
    if kind == "input":
        return [(a,replace(default,storage="bf16")) for a in ARMS] + [
            ((4,3),replace(default, pinned=False, reuse_row=r)) for r in (True,False)]
    if kind == "large":
        return [(a,replace(default,group_windows=48)) for a in ARMS[:2]]
    raise ValueError(kind)


def main():
    kind, target, work = sys.argv[1], Path(sys.argv[2]), Path(os.environ["TMPDIR"])
    assert target.parent == D and not target.exists() and work.parent == D
    assert cuda.device_count() == 1 and "RTX 5080" in cuda.get_device_name()
    free, total = cuda.mem_get_info()
    assert free >= CAP + 1024 * MiB, (free,total)
    assert int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) >= 16*1024**2
    cuda.set_per_process_memory_fraction(CAP/max(total,cuda.get_device_properties(0).total_memory))
    started = clock()
    report = dict(kind=kind, gpu=cuda.get_device_name(), free=free, total=total, cap=CAP, torch=str(torch.__version__),
                  cuda=torch.version.cuda, geometry=narrow.to_dict(), inputs=sha256_file(D/"inputs.sha256"),
                  sources={p.name:sha256_file(p) for p in D.glob("*.py")}, cases=[])
    model = make_model(narrow)
    assert len(set(id(layer) for layer in model.blocks)) == 5
    assert len({p.latent_sign.data_ptr() for _,p in model.named_projections()}) == 15
    initial = [p.detach().cpu() for p in model.parameters()]
    data = SealedRun.open(DATA, PIN)
    assert data.kind == "raw" and len(data.rows) == 5
    report.update(rows=[asdict(r) for r in data.rows], setup=memory())
    for arm, policy in cases(kind):
        result = run(model, initial, data, arm, policy, kind, work)
        report["cases"].append(result)
        report.update(elapsed=clock()-started, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        target.write_text(json.dumps(report, indent=2)+"\n")
    assert all(c.get("exact",True) for c in report["cases"])
    print(kind, "finished", report["elapsed"])


if __name__ == "__main__":
    main()
