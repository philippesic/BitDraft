import argparse
from collections import defaultdict
from pathlib import Path

import gguf
import numpy as np
import torch

from bitdraft.eval.compare import Comparison, run_comparison
from bitdraft.io import file_ref, read_json, resolve_ref, write_json
from bitdraft.model.shortlist import (
    ROWS_ONLY_KEY,
    ROWS_TENSOR,
    SHORTLIST_KEY,
    _verify_rows_only,
    _write_variant,
)
from bitdraft.model.weights import fusion_identity
from bitdraft.train.dataset import load_capture

ART = Path("artifacts").resolve()
ROOT = ART / "broad-1227"
DATA = ROOT / "data"
RELEASE = ART / "release/hf-staging/Qwen3.5-4B-BitDraft-W1_M.gguf"
TARGET = ART / "models/unsloth-current/Qwen3.5-4B-Q4_K_M.gguf"
STOCK = ART / "models/dflash-4b-q4km.gguf"
SPECIAL = {"agentic", "tools", "structured"}


def compact(src, dest):
    prior = gguf.GGUFReader(str(RELEASE))
    current = gguf.GGUFReader(str(src))
    tokens = prior.fields[SHORTLIST_KEY].contents()
    assert len(tokens) == len(set(tokens)) == 65536
    table = next(t for t in prior.tensors if t.name == ROWS_TENSOR)
    full = next(t for t in current.tensors if t.name == "output.weight")
    assert full.tensor_type.name == table.tensor_type.name == "Q4_K"
    rows = full.data.reshape(248320, -1)
    selected = np.ascontiguousarray(rows[tokens])
    assert np.array_equal(selected, table.data.reshape(selected.shape))
    keys = [(k, v.contents()) for k, v in prior.fields.items() if k.startswith(SHORTLIST_KEY)]
    assert dict(keys)[ROWS_ONLY_KEY]
    _write_variant(
        dest,
        current,
        keys,
        {"output.weight": (ROWS_TENSOR, selected, "Q4_K")},
        frozenset({"output.weight"}),
    )
    _verify_rows_only(dest, tuple(tokens), rows)
    return file_ref(dest)


def dev_load(path, model):
    spec = read_json(path)
    manifest = resolve_ref(spec["corpus"], path.parent, verify=True)
    corpus = read_json(manifest)
    assert corpus["target_sha256"] == file_ref(TARGET)["sha256"]
    wanted = defaultdict(list)
    for row in spec["windows"]:
        wanted[row["id"]].append(row["anchor"])
    expected = fusion_identity(model.fusion.operand)
    result = {}
    for entry in corpus["records"]:
        assert entry["role"] == "dev"
        key = entry["id"]
        if key not in wanted:
            continue
        cap = load_capture(entry, manifest.parent, min_labels=3, verify=True)
        if cap.fused:
            assert expected == cap.fusion_sha256
        by_anchor = {v.anchor: v for v in cap.windows}
        windows = [by_anchor[a] for a in wanted[key]]
        assert len(set(wanted[key])) == len(windows)
        result[key] = cap, windows, entry["group"]
    assert set(result) == set(wanted)
    return result


@torch.no_grad()
def diagnose(model, captures):
    rows = []
    for key, (cap, windows, group) in captures.items():
        labels = torch.tensor([w.labels[:3] for w in windows], device=model.vocabulary.device)
        anchors = tuple(w.anchor for w in windows)
        hidden = model.group_hidden(cap.features, cap.tokens, anchors, 4, cap.fused)
        logits = model.scores(hidden[:, 1:].reshape(-1, hidden.shape[-1]))
        loss = torch.nn.functional.cross_entropy(logits, labels.flatten(), reduction="none")
        assert torch.isfinite(loss).all()
        match = logits.argmax(-1).view_as(labels).eq(labels)
        prefix = match.long().cumprod(1)
        rows.append(
            dict(
                id=key,
                group=group,
                category=cap.category,
                n=len(windows),
                top=match.sum(0).tolist(),
                prefix=prefix.sum(0).tolist(),
                loss=loss.view_as(labels).double().sum(0).tolist(),
            )
        )
        del logits, hidden
    return rows


def summarize(rows):
    result = {}
    for name in ("general", "specialist", "all"):
        selected = [
            r for r in rows if name == "all" or (r["category"] in SPECIAL) == (name == "specialist")
        ]
        n = sum(r["n"] for r in selected)
        if n:
            result[name] = dict(
                n=n,
                families=len(selected),
                top=sum(sum(r["top"]) for r in selected) / (3 * n),
                ce=sum(sum(r["loss"]) for r in selected) / (3 * n),
                reach=sum(sum(r["prefix"]) for r in selected) / n,
            )
    return result


def checked_drafter(path):
    actual = file_ref(path)
    receipt = path.parent / "result.json"
    if path.name in ("short.gguf", "plain.gguf") and receipt.is_file():
        key = "compact" if path.name == "short.gguf" else "export"
        expected = read_json(receipt)[key]
        if any(actual[k] != expected[k] for k in ("sha256", "bytes")):
            raise ValueError(f"drafter differs from fit receipt: {path}")
    return actual


def native(output, panel, arms, count=None, cap=None, reverse=False, sampling=None):
    assert not output.exists()
    spec_path = output.with_suffix(".json")
    raw = read_json(panel)
    tasks = raw["tasks"][:count]
    if cap:
        tasks = [dict(t, output_cap=cap) for t in tasks]
    assert all(t["role"] == "dev" for t in tasks)
    workload = output.with_suffix(".tasks.json")
    write_json(workload, {"schema": 1, "tasks": tasks})
    source = ROOT / "v14/runtime.json"
    binary, *libs = read_json(source)["artifacts"]
    target = file_ref(TARGET)
    if target != read_json(DATA / "pilot.json")["target"]:
        raise ValueError("target differs from writer input")
    entries = [{"name": key, "drafter": checked_drafter(p)} for key, p in arms.items()]
    if reverse:
        entries.reverse()
    cfg = dict(
        schema="native-comparison-v1",
        source=file_ref(source),
        binary=binary,
        libraries=libs,
        target=target,
        workload=file_ref(workload),
        arms=[{"name": "target", "drafter": None}, *entries],
        repeats=1,
        warmups=1,
        context=32768,
        depth=3,
        role="dev",
        tier="pilot",
    )
    if sampling:
        cfg["sampling"] = sampling
    write_json(spec_path, cfg)
    Comparison.load(spec_path).verify()
    report = run_comparison(spec_path, output)
    for key in ("target", *arms):
        matched = [r for r in report["rows"] if r["arm"] == key]
        assert len(matched) == len(tasks) * len((sampling or {}).get("seeds", [8101]))
        assert all(r["correct"] for r in matched)
        if key != "target":
            assert all(r["native"]["proposed"] or r["tokens"] <= 1 for r in matched)
        count = sum(r["native"]["proposed"] for r in matched)
        accepted = sum(r["native"]["accepted"] for r in matched)
        rate = sum(r["tokens"] for r in matched) / sum(r["wall_seconds"] for r in matched)
        print(key, len(matched), count, accepted, accepted / max(1, count), rate, flush=True)
    print("NATIVE_DONE", output, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("arms", nargs="+")
    p.add_argument("--panel", default="triage")
    p.add_argument("--count", type=int)
    p.add_argument("--cap", type=int)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--sample", type=Path)
    args = p.parse_args()
    lookup = {"stock": STOCK, "release": RELEASE}
    arms = {}
    for value in args.arms:
        if "=" in value:
            key, path = value.split("=", 1)
            arms[key] = Path(path)
        elif value in lookup:
            arms[value] = lookup[value]
        else:
            arms[value] = ROOT / "fits" / value / "short.gguf"
    assert len(arms) == len(args.arms)
    native(
        args.output,
        DATA / "panels" / (args.panel + ".json"),
        arms,
        args.count,
        args.cap,
        args.reverse,
        read_json(args.sample) if args.sample else None,
    )


if __name__ == "__main__":
    main()
