"""CPU readback, replay staging and matched exposure for the reviewed TRAIN inputs."""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from bitdraft.config import Grouping, Optimization, Schedule, TrainConfig
from bitdraft.data.protection import canonical_identity
from bitdraft.data.streams import verified_shard
from bitdraft.data.tokenizer import json_rows
from bitdraft.io import file_ref, read_json, rebase_ref, sha256_file, write_json
from bitdraft.supervision import prompt_identity
from bitdraft.train.dataset import TrainingCorpus
from bitdraft.train.trainer import label_weights
from experiments.dataset_screen import history, pin, require, verify

GROUPING = Grouping(logical_windows=58)
MODELS = {
    "source": (
        "overnight-1226/sources/bf16/qwen35-4b-dflash-bf16.gguf",
        "18cefa06c73309385eff05eae315d9e91c0606e44f8994e61c08c63683894521",
    ),
    "baseline": (
        "models/dflash-4b-q4km.gguf",
        "83586a63eab58b4ef9dd1d72de667738fcedb289e97d98d01d8df66f23df610f",
    ),
    "vocabulary": (
        "nvfp4-qualification-1227/head.gguf",
        "b86252053566b379ebad590b4b6473bf3a4ee73c4f24f01e73d3314ca39ab19e",
    ),
}


def schedule(updates):
    return Schedule(final_update=updates, warmup_updates=round(0.02 * updates))


def exposure(path, bank, minimum, seed):
    totals = defaultdict(Counter)
    per_record = {}
    with TrainingCorpus(path, seed, grouping=GROUPING, min_labels=minimum, verify=True) as corpus:
        steps = corpus.groups_per_pass
        curve = schedule(steps)
        clocks = defaultdict(Counter)
        for step in range(steps):
            idx, windows, _ = corpus.group(step)
            clocks[idx].update(
                updates=1, lr_multiplier=curve.multiplier(step), windows=len(windows)
            )
        for idx, row in enumerate(corpus.rows):
            meta = read_json(pin(row.entry["metadata"], row.root))
            r = bank[row.identity]
            writer = meta["token_replay"]["writer"]
            require(
                r["role"] == "train"
                and row.group == r["group"]
                and prompt_identity(meta) == r["token_sha256"],
                "wrong capture",
            )
            require(
                writer["output_cap"] == r["output_cap"]
                and (writer["temperature"] > 0) == ("sampling" in r),
                "changed answer policy",
            )
            if "sampling" not in r:
                require(
                    meta["token_replay"]["differing_tokens"] == 0
                    and meta["token_replay"]["eos_agreement"] is not False,
                    "greedy mismatch",
                )
            length = r["input_tokens"]
            capped = writer["stop_type"] == "limit"
            n = len(row.anchors)
            require(clocks[idx]["windows"] == n, "repeated or missing exposures")
            counts = clocks[idx] | Counter()
            counts.update(
                records=1,
                active=int(n > 0),
                input_tokens=length,
                answers=len(meta["input_tokens"]) - length,
                capped=int(capped),
                positions=len({a + i for a in row.anchors for i in range(3)}),
                labels=3 * n,
                first_tokens=int(length - 1 in row.anchors),
            )
            per_record[row.identity] = counts
            for group in (
                "all",
                "source/" + row.source,
                "domain/" + row.category,
                "history/" + str(history(r)),
                "thinking/" + str(r["thinking"]),
                "sampling/" + ("sampled" if "sampling" in r else "greedy"),
                "stop/" + writer["stop_type"],
                "length/" + str(max(k for k in (0, 128, 512, 2048, 8192) if k <= length)),
            ):
                totals[group].update(counts)
        require(totals["all"]["positions"] == corpus.unique_positions, "position accounting")
    return dict(
        minimum=minimum,
        seed=seed,
        logical_windows=58,
        slot_weights=label_weights(3).tolist(),
        totals=totals,
        rows=per_record,
    )


def historical(root, out):
    path = root / "broad-1227/data/train.json"
    bank = root / "broad-1227/data/bank/bank.jsonl"
    require(
        sha256_file(path) == "e9642c18248a6d4910021a4d39d0e43a924127eaebcf40ecfa49eeb2beec7d50"
        and sha256_file(bank) == "136bd0ac5540d75418458058ff2c1d731784357283f702faa9dbe6bf8bd1857f",
        "changed pilot",
    )
    rows = {r["id"]: r for r in json_rows(bank) if r["role"] == "train"}
    profiles = [exposure(path, rows, m, 8101) for m in (15, 3)]
    require(
        [p["totals"]["all"]["positions"] for p in profiles] == [66600, 84819],
        "pilot counts changed",
    )
    require(not out.exists(), "output exists")
    write_json(out, dict(corpus=file_ref(path), bank=file_ref(bank), profiles=profiles))
    for p in profiles:
        print(p["minimum"], p["totals"]["all"])


def replay_specs(root, bank, stage, manifest):
    helper = read_json(root / "runtime-fix-1227/helpers/result.json")["helpers"]["capture"]
    require(
        helper["sha256"] == "f9fc21d804682c0f3397000c5b8b9e3ef90bfcd6b4de71748aa158697c632762",
        "changed helper",
    )
    pin(helper)
    libraries = read_json(root / "runtime-fix-1227/inventory/runtime.json")["artifacts"][1:]
    for tag, ref in manifest["plans"].items():
        plan = read_json(pin(ref, bank))
        folder = stage / tag
        result = read_json(folder / "writer/result.json")
        writer = read_json(pin(plan["writer"], bank / tag))
        require(
            result["status"] == "complete"
            and read_json(folder / "writer/specification.json") == writer,
            "wrong writer",
        )
        require(
            result["row_ids"] == [k for batch in plan["shards"] for k in batch["ids"]],
            "wrong order",
        )
        out = folder / "specs"
        out.mkdir(exist_ok=False)
        for i, (batch, ref) in enumerate(zip(plan["shards"], result["shards"], strict=True)):
            path = pin(ref, folder / "writer")
            verified_shard(path, batch["binding"])
            require([r["id"] for r in read_json(path)["records"]] == batch["ids"], "wrong shard")
            spec = dict(
                schema="token-replay-v1",
                binary=helper,
                libraries=libraries,
                target=writer["target"],
                ids=batch["ids"],
                streams=[file_ref(path, out)],
                context=writer["slot_context"],
                feature_dtype="float16",
                chunk=32,
                capture_limit_bytes=batch["max_tokens"] * 40960,
            )
            write_json(out / f"{i:03}.json", spec)


def collect(stage, tag, expected, calibration):
    entries = {}
    base = None
    for path in sorted((stage / tag / "fused").glob("*/corpus.json")):
        data = read_json(path)
        require(
            data["schema"] == "fused-corpus-v1"
            and data["fusion"]["frozen_baseline"]["sha256"] == MODELS["baseline"][1],
            "unexpected fusion",
        )
        if base is None:
            base = data
        require(
            base["protected"] == data["protected"]
            and data["fusion"]["sha256"] == base["fusion"]["sha256"],
            "inconsistent components",
        )
        with TrainingCorpus(
            path, verify=True, min_labels=3, calibration_only=calibration
        ) as corpus:
            require(corpus.screened, "unscreened component")
            for idx, row in enumerate(corpus.rows):
                k = row.identity
                require(
                    k not in entries and expected[k]["screen"] == row.entry["screen"],
                    "unexpected binding",
                )
                require(
                    len(row.anchors) >= (8 if calibration else 1),
                    "insufficient anchors, stop and review",
                )
                meta = read_json(pin(row.entry["metadata"], path.parent))
                if "sampling" not in expected[k]:
                    require(
                        meta["token_replay"]["differing_tokens"] == 0
                        and meta["token_replay"]["eos_agreement"] is not False,
                        "greedy drift",
                    )
                require(corpus.load(idx).fused, "missing fused features")
                for ref in row.entry["files"]:
                    if Path(ref["path"]).name != "fused.f16":
                        pin(ref, path.parent)
                entries[k] = row
    require(entries.keys() == expected.keys() and base is not None, "missing fused records")
    return entries, base


def matched(rows, count, seed):
    indices = sorted(random.Random(seed).sample(range(len(rows)), count))
    return [rows[i] for i in indices]


def assemble(path, template, entries, selected):
    rows = []
    for k, anchors in selected.items():
        row = entries[k]
        fields = dict(
            metadata=rebase_ref(row.entry["metadata"], path.parent, source=row.root),
            files=[rebase_ref(v, path.parent, source=row.root) for v in row.entry["files"]],
        )
        if anchors is not None:
            fields["matched_anchors"] = anchors
        rows.append(row.entry | fields)
    return write_json(
        path,
        dict(
            schema=template["schema"],
            target_sha256=template["target_sha256"],
            protected=template["protected"],
            fusion={"sha256": template["fusion"]["sha256"]},
            records=rows,
            expected_train=len(rows),
        ),
    )


def qualify(root, bank, stage, manifest):
    out = stage / "matched"
    out.mkdir(exist_ok=False)
    models = {k: file_ref(root / name, out) for k, (name, _) in MODELS.items()}
    require(all(models[k]["sha256"] == sha for k, (_, sha) in MODELS.items()), "changed model")
    rows = {}
    entries = {}
    templates = {}
    for tag in manifest["plans"]:
        expected = {r["id"]: r for r in json_rows(bank / tag / "train.jsonl")}
        part, templates[tag] = collect(stage, tag, expected, tag == "calibration")
        entries.update(part)
        rows.update(expected)
    require(len({t["fusion"]["sha256"] for t in templates.values()}) == 1, "different fusion")
    cal = assemble(
        out / "calibration.json",
        templates["calibration"],
        entries,
        {k: None for k in sorted(entries) if rows[k]["screen"]["purpose"] == "calibration"},
    )
    for i, draw in enumerate(manifest["draws"]):
        quotas = [
            min(len(entries[k].anchors) for k in group)
            for group in zip(*(d["ids"] for d in draw.values()), strict=True)
        ]
        for seed in manifest["seeds"]:
            plans = set()
            for lane, data in draw.items():
                prefix = f"d{i + 1}-{seed}-{lane}"
                selected = {
                    k: matched(entries[k].anchors, n, seed * 10000 + j)
                    for j, (k, n) in enumerate(zip(data["ids"], quotas, strict=True))
                }
                path = assemble(out / (prefix + ".json"), templates["control"], entries, selected)
                summary = exposure(path, rows, 3, seed)
                write_json(out / (prefix + "-exposure.json"), summary)
                with TrainingCorpus(
                    path, seed, grouping=GROUPING, min_labels=3, verify=True
                ) as corpus:
                    steps = corpus.groups_per_pass
                    plans.add(canonical_identity([corpus.group(j)[:2] for j in range(steps)]))
                    require(corpus.count == sum(quotas), "wrong exposure")
                cfg = write_json(
                    out / (prefix + "-train.json"),
                    models
                    | dict(
                        corpus=file_ref(path, out),
                        calibration_corpus=file_ref(cal, out),
                        calibration=manifest["calibration"],
                        slots=4,
                        min_labels=3,
                        seed=seed,
                        updates=steps,
                        grouping=GROUPING.encode(),
                        optimization=Optimization(schedule=schedule(steps)).encode(),
                        output=prefix + "-run",
                    ),
                )
                TrainConfig.from_file(cfg)
            require(len(plans) == 1, "mismatched logical updates")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["historical", "replay-specs", "match"])
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("bank", type=Path, nargs="?")
    cli.add_argument("sha", nargs="?")
    args = cli.parse_args()
    root = args.root.resolve()
    if args.action == "historical":
        historical(root, args.output)
    else:
        manifest = verify(root, args.bank, args.sha)
        fn = replay_specs if args.action == "replay-specs" else qualify
        fn(root, args.bank, args.output, manifest)


if __name__ == "__main__":
    main()
