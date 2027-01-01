from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from bitdraft.glimmer.trainer.dflash2_model import DFlash2Control, greedy_walk_lattice
from bitdraft.io import read_json, sha256_file, write_json

from .glimmer_capture import TAPS, WIDTH, read_row
from .glimmer_fit import DEV, DEV_SHA, load_hybrid, shared_tables
from .glimmer_parity import TARGET
from .glimmer_parity import TARGET_PIN as TARGET_SHA
from .glimmer_probe_data import admitted


def prefix(pred: Tensor, labels: Tensor) -> list[int]:
    return [int(n) for n in (pred == labels).long().cumprod(dim=1).sum(1).tolist()]


def selector(
    model: DFlash2Control, hidden: Tensor, ids: Tensor, labels: Tensor, controls: bool
) -> dict[str, list[int]]:
    cand, scores, _ = model.selector_lattice(hidden, ids)
    walk = torch.tensor(greedy_walk_lattice(cand, scores), device=ids.device)
    out = {"walk": prefix(walk, labels)}
    if controls:
        out["independent"] = prefix(cand[:, 1:, 0], labels)
        out["oracle"] = (
            (cand[:, 1:] == labels[:, :, None]).any(-1).long().cumprod(1).sum(1).tolist()
        )
        rows = torch.cat((ids, cand.flatten())).unique()
        for bits in [4, 8]:
            buffers = []
            for table in (model.selector_predecessor, model.selector_successor):
                assert table is not None
                buffers.append((table, table[rows]))
                lim = (1 << (bits - 1)) - 1
                x = buffers[-1][1].float().view(-1, 32)
                scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / lim
                table[rows] = ((x / scale).round() * scale).view(len(rows), -1).to(table.dtype)
            try:
                c, s, _ = model.selector_lattice(hidden, ids)
                if not torch.equal(c, cand):
                    raise ValueError("selector changed shortlist")
                out[f"selector{bits}"] = prefix(
                    torch.tensor(greedy_walk_lattice(c, s), device=ids.device), labels
                )
            finally:
                for target, saved in buffers:
                    target[rows] = saved
    return out


def bf16(folder: Path, raw: Tensor) -> Tensor:
    rows = json.loads((folder / "row.json").read_bytes())["int8"]
    out = []
    for tap in TAPS:
        path = folder / f"{tap}.bf16"
        if sha256_file(path) != rows[str(tap)]["bf16"]:
            raise ValueError("BF16 control pin")
        out.append(
            torch.from_numpy(np.fromfile(path, dtype="<u2"))
            .view(torch.bfloat16)
            .view(len(raw), WIDTH)
        )
    return torch.cat(out, dim=1).float()


@torch.no_grad()
def run(
    root: Path,
    audit: Path,
    n: int,
    windows: int,
    device: str,
    output: Path,
    variant: Path | None = None,
    layer_sweep: bool = False,
) -> None:
    if output.exists() or not 0 < windows <= 64:
        raise ValueError("fresh output and 1–64 windows required")
    if layer_sweep and variant is not None:
        raise ValueError("layer sweep requires the pinned Dev control")
    accepted = admitted(root, n, read_json(audit))
    draft = DEV
    digest = DEV_SHA
    if variant is not None:
        report = read_json(variant / "report.json")
        if report["source"] != DEV_SHA or not isinstance(report["sha256"], str):
            raise ValueError("wrong variant provenance")
        draft = variant / "dev.gguf"
        digest = report["sha256"]
    model = load_hybrid(draft, digest, shared_tables(TARGET), TARGET_SHA).eval().to(device)
    layers = tuple(range(model.geometry.layers))
    profiles: dict[str, tuple[int, tuple[int, ...]]] = {}
    if layer_sweep:
        for limit in (16, 128, 512, 1024):
            profiles[f"past{limit}_sink0"] = (limit, ())
        for layer in layers:
            profiles[f"only{layer}_past16"] = (16, (layer,))
            profiles[f"only{layer}_past128"] = (128, (layer,))
            profiles[f"bound{layer}_past16"] = (16, tuple(i for i in layers if i != layer))
        profiles["first2_past128"] = (128, layers[:2])
        profiles["last2_past128"] = (128, layers[-2:])
        profiles["all_native"] = (16, layers)
        print("profiles", profiles, model.geometry.swa_pattern, model.geometry.window, flush=True)
    print("loaded", flush=True)
    reports = []
    for i, pin in accepted.items():
        folder = root / f"{i:06d}"
        path = folder / "row.json"
        row = read_json(path)
        if row.get("sampling") is not None:
            continue
        tokens, p, raw, _, _ = read_row(path, pin)
        count = len(tokens) - p - 3
        if count <= 0:
            continue
        anchors = tuple(
            int(a) for a in np.linspace(p, len(tokens) - 4, min(windows, count), dtype=int)
        )
        ids = torch.tensor([tokens[a] for a in anchors], device=device)
        truth = torch.tensor([tokens[a + 1 : a + 4] for a in anchors], device=device)

        def fuse(features: Tensor) -> Tensor:
            return torch.cat(
                [model.fusion.forward(block.to(device)) for block in features.split(512)]
            )

        encoded = fuse(raw)
        results: dict[str, list[int]] = {}
        for length, sinks in [
            (None, 0),
            (1, 0),
            (4, 0),
            (16, 0),
            (32, 0),
            (128, 0),
            (512, 0),
            (16, 4),
        ]:
            hidden = model.group_hidden(
                encoded, tokens, anchors, 4, fused=True, history=length, sinks=sinks
            )
            if variant is not None or layer_sweep:
                results.update(selector(model, hidden, ids, truth, False))
                break
            scores = selector(model, hidden, ids, truth, length is None)
            if length is None:
                results.update(scores)
            else:
                results[f"past{length}_sink{sinks}"] = scores["walk"]
        for name, (limit, native) in profiles.items():
            hidden = model.group_hidden(
                encoded, tokens, anchors, 4, fused=True, history=limit, full_history_layers=native
            )
            results[name] = selector(model, hidden, ids, truth, False)["walk"]
        if layer_sweep and results["all_native"] != results["walk"]:
            raise ValueError("native layer masks changed predictions")
        if i < 8 and variant is None and not layer_sweep:
            hidden = model.group_hidden(fuse(bf16(folder, raw)), tokens, anchors, 4, fused=True)
            results["bf16"] = selector(model, hidden, ids, truth, False)["walk"]
        if variant is None and not layer_sweep:
            raw[:, : WIDTH * 2] = 0
            hidden = model.group_hidden(fuse(raw), tokens, anchors, 4, fused=True)
            results["late"] = selector(model, hidden, ids, truth, False)["walk"]
        reports.append(
            dict(
                index=i,
                sha256=pin,
                prompt=p,
                category=row["category"],
                anchors=list(anchors),
                prefix=results,
            )
        )
        print(
            "index", i, "starts", len(anchors), {k: sum(v) for k, v in results.items()}, flush=True
        )
    if not reports:
        raise ValueError("no eligible rows")
    write_json(
        output,
        dict(
            schema="glimmer-dev-history-v1",
            draft=digest,
            target=TARGET_SHA,
            audit=sha256_file(audit),
            profiles=profiles,
            reports=reports,
        ),
    )
    print("HISTORY PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("n", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--windows", type=int, default=24)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--variant", type=Path)
    parser.add_argument("--layer-sweep", action="store_true")
    args = parser.parse_args()
    run(
        args.root,
        args.audit,
        args.n,
        args.windows,
        args.device,
        args.output,
        args.variant,
        args.layer_sweep,
    )
