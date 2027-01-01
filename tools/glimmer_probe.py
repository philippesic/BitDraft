from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bitdraft.clock import now
from bitdraft.glimmer.data.spec import GLIMMER_GGUF_TAPS, GLIMMER_VOCAB_SIZE
from bitdraft.io import Record, parse_json, record, sha256_bytes, write_json
from tools.glimmer_probe_data import DEPTH, PIN, Data, captures, prepare


@dataclass(frozen=True)
class Arm:
    taps: tuple[int, ...] = (0, 1, 2, 3, 4)
    history: int = 1
    attention: bool = False
    condition: bool = False
    binary: bool = False
    recurrent: bool = False


ARMS = {
    "anchor": Arm(()),
    **{f"tap{layer}": Arm((i,)) for i, layer in enumerate(GLIMMER_GGUF_TAPS)},
    "late": Arm((2, 3, 4)),
    "latest": Arm(),
    **{f"fixed{n}": Arm(history=n) for n in (2, 4, 8, 16, 32, 128)},
    "attention16": Arm(history=16, attention=True),
    "attention128": Arm(history=128, attention=True),
    "conditioned": Arm(condition=True),
    "mix16": Arm(history=16, condition=True),
    "mix512": Arm(history=512, condition=True),
    "read16": Arm(history=16, attention=True, condition=True),
    "read512": Arm(history=512, attention=True, condition=True),
    "sign_latest": Arm(condition=True, binary=True),
    "sign_mix16": Arm(history=16, condition=True, binary=True),
    "sign_mix512": Arm(history=512, condition=True, binary=True),
    "sign_read16": Arm(history=16, condition=True, attention=True, binary=True),
    "sign_read512": Arm(history=512, condition=True, attention=True, binary=True),
    "recurrent": Arm(condition=True, recurrent=True),
    "binary": Arm(binary=True),
    "binary16": Arm(history=16, binary=True),
    "binary_attn": Arm(history=16, attention=True, binary=True),
}
DEFAULT = ("latest", "anchor", "tap50", "late", "fixed4", "fixed16", "attention16", "conditioned")


class SignLinear(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight
        with torch.no_grad():
            approx = weight.sign() * weight.abs().mean(1, keepdim=True)
        return F.linear(x, weight + (approx - weight).detach(), self.bias)


class SharedReadout(nn.Module):
    table: Tensor

    def __init__(self, width: int, head: Tensor):
        super().__init__()
        self.register_buffer("table", head.detach())
        self.project = nn.Linear(width, head.shape[1], bias=False)
        self.norm = nn.RMSNorm(head.shape[1], eps=1e-6)

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.norm(self.project(x))
        return F.linear(hidden.to(self.table.dtype), self.table)


class Predictor(nn.Module):
    def __init__(
        self,
        arm: Arm,
        channels: int,
        width: int,
        vocab: int,
        shared: Tensor | None = None,
        head: Tensor | None = None,
        expansion: int = 4,
    ):
        super().__init__()
        self.arm = arm
        self.embed = (
            nn.Embedding(vocab + 1, width)
            if shared is None
            else nn.Embedding.from_pretrained(shared, freeze=True)
        )
        self.output = nn.Linear(width, vocab) if head is None else SharedReadout(width, head)
        self.slots = nn.Linear(width, DEPTH * width)
        self.fuse = nn.Linear(channels * len(arm.taps), width, bias=False) if arm.taps else None
        self.read = nn.Linear(width, width, bias=False) if arm.history > 1 else None
        self.query = nn.Linear(width, width, bias=False) if arm.attention else None
        self.bias = nn.Parameter(torch.zeros(arm.history, 8), requires_grad=arm.history > 1)
        inner = expansion * width - width // 2 * (
            int(self.read is not None) + int(self.query is not None)
        )
        layer = SignLinear if arm.binary else nn.Linear
        self.trunk = nn.Sequential(layer(width, inner), nn.SiLU(), layer(inner, width))
        self.transition = nn.Linear(width, width, bias=False) if arm.recurrent else None

    def forward(self, anchors: Tensor, history: Tensor, teacher: Tensor | None = None) -> Tensor:
        if teacher is not None and not self.training:
            raise ValueError("teacher forcing in evaluation")
        state = self.embed(anchors)
        width = state.shape[-1]
        if self.fuse is not None:
            memory = F.layer_norm(self.fuse(history), (width,))
            state = state + memory[:, -1]
            if self.read is not None:
                values = memory.unflatten(-1, (8, width // 8))
                scores = self.bias[None]
                if self.query is not None:
                    key = self.query(state).view(-1, 1, 8, width // 8)
                    scores = scores + (values * key).sum(-1) / math.sqrt(width // 8)
                if self.arm.history > 128:
                    padding = (history == 0).all(-1, keepdim=True)
                    scores = scores.masked_fill(padding, -torch.inf)
                mix = (values * scores.softmax(1).unsqueeze(-1)).sum(1).flatten(1)
                state = state + self.read(mix)
        state = state + self.trunk(F.layer_norm(state, (width,)))
        slots = self.slots(state).view(-1, DEPTH, width)
        if not self.arm.condition:
            return self.output.forward(F.layer_norm(slots, (width,)))
        outputs: list[Tensor] = []
        prev_state = state
        for i in range(DEPTH):
            slot = slots[:, i]
            if i:
                prev = outputs[-1].argmax(-1) if teacher is None else teacher[:, i - 1]
                slot = slot + self.embed(prev)
                if self.transition is not None:
                    slot = slot + self.transition(prev_state)
            prev_state = F.layer_norm(slot, (width,))
            outputs.append(self.output(prev_state))
        return torch.stack(outputs, dim=1)


def metrics(logits: Tensor, labels: Tensor) -> Tensor:
    correct = logits.argmax(-1) == labels
    prefix = correct.cumprod(1).sum(1, keepdim=True)
    return torch.cat([prefix, correct], dim=1)


def fit(
    data: Data,
    name: str,
    seed: int,
    width: int,
    epochs: int,
    batch: int,
    shared: Tensor | None,
    head: Tensor | None = None,
    expansion: int = 4,
    lr: float = 0.003,
    head_gain: float = 1.0,
) -> tuple[Record, Tensor]:
    tick = now()
    arm = ARMS[name]
    device = data.history.device
    torch.manual_seed(seed)
    order = torch.Generator(device=device).manual_seed(seed)
    model = Predictor(
        arm, data.history.shape[-1], width, len(data.shortlist), shared, head, expansion
    ).to(device)
    if isinstance(model.output, SharedReadout):
        nn.init.constant_(model.output.norm.weight, head_gain)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses: list[float] = []
    for epoch in range(epochs):
        shuffled = data.fit[torch.randperm(len(data.fit), generator=order, device=device)]
        running = torch.zeros(2, device=device)
        for ids in shuffled.split(batch):
            y = data.labels[ids]
            anchors, history = data.batch(ids, arm.history, arm.taps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model.forward(anchors, history, y if arm.condition else None)
                total = F.cross_entropy(
                    logits.flatten(0, 1),
                    y.flatten(),
                    ignore_index=len(data.shortlist),
                    reduction="sum",
                )
            valid = (y != len(data.shortlist)).sum()
            loss = total / valid.clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running[0] += total.detach()
            running[1] += valid
        value = float(running[0] / running[1])
        if not math.isfinite(value):
            raise ValueError("nonfinite train loss")
        losses.append(value)
        print(f"arm={name} seed={seed} epoch={epoch + 1} fit_ce={value:.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        counts = []
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for ids in data.diagnostic.split(batch):
                pred = model.forward(*data.batch(ids, arm.history, arm.taps))
                counts.append(metrics(pred, data.labels[ids]))
        scores = torch.cat(counts).cpu()
    means = scores.double().mean(0)
    result: Record = {
        "arm": name,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "taps": [GLIMMER_GGUF_TAPS[i] for i in arm.taps],
        "history": arm.history,
        "dynamic_attention": arm.attention,
        "binary_trunk": arm.binary,
        "recurrent": arm.recurrent,
        "teacher_forcing_train_only": arm.condition,
        "shared_head": head is not None,
        "train_ce_in_vocab": losses,
        "seconds": now() - tick,
        "diagnostic_prefix": means[0].item(),
        "diagnostic_exact": means[1:].tolist(),
    }
    print(json.dumps(result), flush=True)
    return result, scores


def summarize(data: Data, scores: dict[str, list[Tensor]]) -> Record:
    groups = data.families[data.diagnostic].cpu()
    unique, inverse, sizes = torch.unique(groups, return_inverse=True, return_counts=True)
    draws = torch.randint(
        len(unique), (1000, len(unique)), generator=torch.Generator().manual_seed(122)
    )

    def interval(delta: Tensor) -> list[float]:
        totals = torch.zeros(len(unique), dtype=torch.float64).index_add_(0, inverse, delta)
        bootstrap = totals[draws].sum(1) / sizes[draws].sum(1)
        return [bootstrap.quantile(p).item() for p in (0.025, 0.975)]

    summary: Record = {}
    baseline = torch.stack(scores["latest"]).double().mean(0)[:, 0]
    for name, repeats in scores.items():
        avg = torch.stack(repeats).double().mean(0)
        delta = avg[:, 0] - baseline
        categories = sorted({data.categories[i] for i in unique})
        splits = {}
        for category in categories:
            keep = torch.tensor([data.categories[i] == category for i in unique])[inverse]
            splits[category] = {
                "windows": int(keep.sum()),
                "prefix": avg[keep, 0].mean().item(),
                "delta": delta[keep].mean().item(),
            }
        stats: Record = {
            "prefix": avg[:, 0].mean().item(),
            "exact": avg[:, 1:].mean(0).tolist(),
            "delta_vs_latest": delta.mean().item(),
            "paired_family_ci95": interval(delta),
            "by_category": splits,
        }
        control = {
            "attention16": "fixed16",
            "attention128": "fixed128",
            "binary16": "fixed16",
            "binary_attn": "attention16",
            "recurrent": "conditioned",
            "mix16": "conditioned",
            "mix512": "conditioned",
            "read16": "mix16",
            "read512": "mix512",
            "sign_latest": "conditioned",
            "sign_mix16": "mix16",
            "sign_mix512": "mix512",
            "sign_read16": "read16",
            "sign_read512": "read512",
        }.get(name)
        if control and control in scores:
            pair = (
                torch.stack(repeats).double()[:, :, 0]
                - torch.stack(scores[control]).double()[:, :, 0]
            )
            stats[f"delta_vs_{control}_by_seed"] = pair.mean(1).tolist()
            stats[f"paired_vs_{control}_ci95"] = interval(pair.mean(0))
        if "conditioned" in scores:
            delta_pair = (
                torch.stack(repeats).double()[:, :, 0]
                - torch.stack(scores["conditioned"]).double()[:, :, 0]
            )
            stats["delta_vs_conditioned_by_seed"] = delta_pair.mean(1).tolist()
            stats["paired_vs_conditioned_ci95"] = interval(delta_pair.mean(0))
        summary[name] = stats
    return summary


def projected_anchors(shortlist: Tensor, width: int) -> Tensor:
    from tools.glimmer_fit import TARGET, shared_tables

    inputs, _ = shared_tables(TARGET, tuple(shortlist.tolist()))
    projection = torch.randn(inputs.shape[1], width, generator=torch.Generator().manual_seed(124))
    projected = F.layer_norm(inputs.float() @ projection, (width,))
    return torch.cat((projected, torch.zeros(1, width)))


def full_tables(width: int, device: torch.device) -> tuple[Tensor, Tensor]:
    from tools.glimmer_fit import TARGET, shared_tables

    inputs, head = shared_tables(TARGET)
    projection = torch.randn(
        inputs.shape[1], width, generator=torch.Generator().manual_seed(124)
    ).to(device, dtype=inputs.dtype)
    anchors = torch.cat(
        [
            F.layer_norm((chunk.to(device) @ projection).float(), (width,))
            for chunk in inputs.split(4096)
        ]
    )
    return anchors, head.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Greedy TRAIN-only d3 architecture proxy")
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=DEFAULT)
    parser.add_argument("--seeds", nargs="+", type=int, default=(13, 37))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--windows", type=int, default=128)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--channels", type=int, default=512)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--full-head", action="store_true")
    parser.add_argument("--expansion", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--head-gain", type=float, default=1.0)
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.output.is_symlink()
        or args.output.with_suffix(".partial.json").exists()
        or "latest" not in args.arms
        or len(set(args.arms)) != len(args.arms)
        or len(set(args.seeds)) != len(args.seeds)
        or args.width % 8
        or args.expansion < 2
        or not 0 < args.lr <= 1
        or not 0 < args.head_gain <= 10
        or args.channels < 0
        or min(args.width, args.epochs, args.batch, args.vocab, args.windows) < 1
    ):
        parser.error(
            "use a new output, distinct arms including latest, distinct seeds and valid dimensions"
        )
    torch.set_num_threads(2)
    audit = args.audit.read_bytes()
    report = record(parse_json(audit.decode()))
    data = prepare(
        captures(args.root, args.rows, report),
        torch.device(args.device),
        args.windows,
        args.channels,
        GLIMMER_VOCAB_SIZE if args.full_head else args.vocab,
        max(ARMS[name].history for name in args.arms),
    )
    print(json.dumps({k: v for k, v in data.provenance.items() if k != "capture_pins"}), flush=True)
    head = None
    shared: Tensor | None
    if args.full_head:
        shared, head = full_tables(args.width, torch.device(args.device))
        print("shared output", tuple(head.shape), head.dtype, flush=True)
    else:
        shared = projected_anchors(data.shortlist, args.width) if args.shared else None
    records: list[Record] = []
    scores: dict[str, list[Tensor]] = {arm: [] for arm in args.arms}
    for seed in args.seeds:
        for name in args.arms:
            result, values = fit(
                data,
                name,
                seed,
                args.width,
                args.epochs,
                args.batch,
                shared,
                head,
                args.expansion,
                args.lr,
                args.head_gain,
            )
            records.append(result)
            scores[name].append(values)
            if scores["latest"]:
                length = len(scores["latest"])
                write_json(
                    args.output.with_suffix(".partial.json"),
                    dict(
                        runs=records,
                        summary=summarize(
                            data, {k: v[:length] for k, v in scores.items() if len(v) >= length}
                        ),
                    ),
                )
    write_json(
        args.output,
        {
            "schema": "glimmer-train-d3-proxy-v1",
            "bank": report.get("train_sha256", PIN),
            "audit_sha256": sha256_bytes(audit),
            "scope": "greedy TRAIN internal folds only, OOV counts as miss, no live acceptance claim",
            "config": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
            "data": data.provenance,
            "runs": records,
            "summary": summarize(data, scores),
        },
    )
    print("PROBE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
