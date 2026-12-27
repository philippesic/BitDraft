"""Rebuild the December 27 TRAIN screen from the pinned local audit inputs."""

import argparse
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from bitdraft.data.bank import bucket, candidates, comparison_texts, finalize, text_fingerprints
from bitdraft.data.protection import canonical_identity as digest
from bitdraft.data.protection import (
    code_tokens,
    protected_names,
    sensitive_text,
    source_names,
    tool_families,
)
from bitdraft.data.sources import ADMITTED_LICENSES, reviewed_branches
from bitdraft.data.streams import shard_binding
from bitdraft.data.tokenizer import Tokenizer, json_rows, parquet_rows
from bitdraft.data.writer import balanced, load_bank, prepared, screen_row
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    canonical_json,
    file_ref,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
    write_json,
)

PINS = {
    "split-audit-1227/eligibility.json": "7e43e2e528da1998d8fe1ed7f99c612166f534df491b867811ef574d7589421b",
    "split-audit-1227/history.json": "8df4fe131011efcab039a33fbf34b9b1d16545a9b34047438aadb7abde036f5f",
    "nvfp4-qualification-1227/manifest.json": "df01da64bf6a53ee4c2f2c27e1de97813a9cfb4e257779f6cf9fd29571404b7c",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pin(ref, root=Path(".")):
    require("sha256" in ref and "bytes" in ref, "missing input digest")
    return resolve_ref(ref, root, verify=True)


def names(row):
    return source_names(row) | text_fingerprints(row) | {row["token_sha256"]}


def eligible(row, cfg):
    family = row.get("split", row["group"])
    old = family if row["source"] == "swe-rebench" else row["group"]
    return (
        row.get("inherited_role") != "dev"
        and bucket(["role", old], 9301) >= 30
        and bucket(["role", family], cfg["seed"]) >= cfg["dev_permille"]
    )


def inputs(root):
    for name, expected in PINS.items():
        require(sha256_file(root / name) == expected, name)
    old = root / "data-followup-1227"
    audit = root / "split-audit-1227"
    nv = root / "nvfp4-qualification-1227"
    ruling = read_json(audit / "eligibility.json")
    for ref in ruling["inputs"]:
        pin(ref)
    for folder in (old, nv):
        manifest = read_json(folder / "manifest.json")
        for name, ref in manifest["files"].items():
            require(pin(ref, folder) == folder / name, name)
    for ref in read_json(pin(manifest["runtime"]))["artifacts"]:
        pin(ref)
    inventory = read_json(old / "inventory.json")
    for path, expected in inventory["pins"].items():
        require(sha256_file(Path(path)) == expected, path)
    for ref in inventory["november_refs"] + inventory["bfcl"]:
        pin(ref)
    cfg = read_json(root / "broad-1227/data/select.json")
    for src in cfg["sources"]:
        if src["kind"] == "swe-rebench":
            src["limit"] = 7000
    deny = protected_names(audit / "train-exclusions.json")
    require(
        len(deny) == 105092 and protected_names(nv / "protection.json") <= deny,
        "incomplete exclusion list",
    )
    for ref in cfg["exclusions"]:
        require(set(read_json(pin(ref))["identities"]) <= deny, "lost frozen exclusions")
    original = list(json_rows(nv / "train.jsonl"))
    accepted = set(ruling["fresh_train"]["eligible_ids"])
    quarantine = {r["id"] for r in ruling["fresh_train"]["quarantine"]}
    require(
        len(original) == 1000 and len(accepted) == 974 and len(quarantine) == 26, "wrong roster"
    )
    for row in original:
        require(
            (row["id"] in accepted) == (not names(row) & deny) == (row["id"] not in quarantine),
            "eligibility mismatch",
        )
    for path in (
        nv / "dev.jsonl",
        root / "broad-1227/data/bank/bank.jsonl",
        root / "broad-1227/data/mix/bank.jsonl",
    ):
        for row in json_rows(path):
            require(source_names(row) | {row["token_sha256"]} <= deny, "missing reserved identity")
    return cfg, read_json(nv / "writer.json"), original, accepted, deny


def history(row):
    return sum(m["role"] == "assistant" for m in row["messages"])


def issue_prompt(row):
    messages = row["messages"]
    require([m["role"] for m in messages[:2]] == ["system", "user"], "unexpected agent opening")
    return row | {"messages": messages[:2], "trajectory_sha256": digest(messages), "cut": 2}


def pool(root, cfg, original, accepted, deny):
    saved = read_json(root / "data-followup-1227/selection.json")["raw_digest"]
    wanted = {r["id"]: r for r in original}
    source_rows = {}
    matched = {}
    alternatives = defaultdict(list)
    licenses = {}
    for s in cfg["sources"]:
        if s["kind"] == "nemotron":
            for entry in parquet_rows(pin(s["artifact"]), ["uuid", "license"]):
                licenses[entry["uuid"]] = entry["license"]
        if s["kind"] == "oasst2-trees":
            trees = pin(s["artifact"])
    needed = {r["category"] for r in original if r["id"] not in accepted}
    for s in cfg["sources"]:
        if s["kind"] == "hermes":
            s["limit"] = 2000
    for src, sha, r in candidates(cfg, root):
        k = r["id"]
        if k not in wanted and r["category"] not in needed:
            continue
        if not eligible(r, cfg):
            continue
        row = r | {
            "role": "train",
            "ancestry": "verified",
            "source_sha256": sha,
            **{v: src[v] for v in ("license", "repository", "revision")},
        }
        if src["kind"] == "nemotron":
            row["source_license"] = licenses[r["source_key"]]
            require(row["source_license"].lower() in ADMITTED_LICENSES, "invalid row license")
        if k in wanted:
            if digest(row) == saved[k]:
                source_rows[k] = row
                if k in accepted and r["source"] == "swe-rebench" and history(row):
                    matched[k] = issue_prompt(row)
            continue
        if row["source"] == "swe-rebench":
            row = issue_prompt(row)
        if source_names(row) & deny or sensitive_text(row):
            continue
        alternatives[row["category"]].append(row)
    require(source_rows.keys() == wanted.keys(), "source recovery failed")
    roots = {
        r["source_key"]: r
        for k, r in source_rows.items()
        if k in accepted and r["source"] == "oasst2"
    }
    for r in reviewed_branches(trees, roots):
        if not sensitive_text(r):
            matched.setdefault(r["id"], r)
    used = set().union(*(names(row) for row in original))
    fresh = []
    for category, count in {
        "code": 100,
        "agentic": 52,
        "tools": 450,
        "writing": 40,
        "documents": 32,
    }.items():
        found = set()
        for row in sorted(
            alternatives[category],
            key=lambda r: (digest({"id": r["id"], "seed": cfg["seed"]}), len(canonical_json(r))),
        ):
            family = row.get("split", row["group"])
            if family in found or source_names(row) & used:
                continue
            fresh.append(row)
            found.add(family)
            if len(found) == count:
                break
    return source_rows, fresh + list(matched.values())


def prepare(root, out):
    cfg, writer, original, accepted, deny = inputs(root)
    raw, prospects = pool(root, cfg, original, accepted, deny)
    print("Recovered", len(raw), "prospects", Counter(r["source"] for r in prospects), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    proposed = []
    rejects = Counter()
    seen = set()
    with Tokenizer(pin(writer["tokenizer"]), pin(writer["target"]), out / "tokenizer.log") as tok:
        for row in original:
            if row["id"] not in accepted:
                continue
            rebuilt = finalize(
                raw[row["id"]],
                cfg,
                cfg["seed"],
                tok,
                cfg["maximum_input_tokens"],
                deny,
                seen,
                rejects,
            )
            require(
                rebuilt and rebuilt | dict(order=row["order"], protection=row["protection"]) == row,
                "source reconstruction failed " + row["id"],
            )
            prepared(row, tok, writer["seed"])
        for r in prospects:
            final = finalize(
                r, cfg, cfg["seed"], tok, cfg["maximum_input_tokens"], deny, seen, rejects
            )
            if final and not sensitive_text(final) and not names(final) & deny:
                proposed.append(dict(raw=r, final=final))
    print("Proposed", Counter(r["raw"]["source"] for r in proposed), rejects)
    write_json(out / "proposed.json", dict(proposals=proposed, raw=raw), indent=None)


class Overlaps:
    def __init__(self, proposals):
        self.index = defaultdict(list)
        self.exact = defaultdict(set)
        self.aliases = defaultdict(set)
        self.conflicts = defaultdict(set)
        self.counts = Counter()
        for p in proposals:
            r = p["raw"]
            for alias in names(p["final"]) | source_names(r):
                self.aliases[alias].add(r["id"])
            texts = comparison_texts(r)
            if r["source"] == "oasst2":
                texts.update(m["content"] for m in r["messages"])
            for text in sorted(texts):
                self.compare(text, r["id"], "candidate", add=True)

    def compare(self, text, key, label, add=False):
        words = code_tokens(unicodedata.normalize("NFKC", text).casefold())
        if not words:
            return
        self.counts[label] += 1
        exact = hash(tuple(words))
        hits = set(self.exact.get(exact, ()))
        if add:
            self.exact[exact].add(key)
        if len(words) >= 8:
            for width in (5, 13):
                grams = {hash(g) for g in zip(*(words[i:] for i in range(width)), strict=False)}
                votes = Counter()
                for gram in grams:
                    votes.update(self.index.get(gram, ()))
                for (other, size, n, _), count in votes.items():
                    short = width == 5 and min(len(words), n) < 24
                    threshold = 0.35 if width == 13 else (0.8 if short else 0.65)
                    if count >= (4 if short else 12) and count >= threshold * min(size, len(grams)):
                        hits.add(other)
                if add:
                    info = key, len(grams), len(words), exact
                    for gram in grams:
                        self.index[gram].append(info)
        for other in hits - {key}:
            self.conflicts[other].add((label, key))
            if add:
                self.conflicts[key].add((label, other))

    def check(self, row, label):
        keys = source_names(row) | text_fingerprints(row)
        if row["source"] in {"hermes", "toolace"}:
            keys.update(tool_families(row["tools"]))
        for name in keys:
            for other in self.aliases.get(name, ()):
                if other != row["id"]:
                    self.conflicts[other].add((label, row["id"]))
        for text in comparison_texts(row):
            self.compare(text, row["id"], label)


def historical(index, root, cfg):
    audit = root / "split-audit-1227"
    previous = read_json(audit / "history.json")
    retained = set(previous["retained_train"])
    namespace = dict(
        Record=Record,
        record=record,
        sequence=sequence,
        string=string,
        identity=digest,
        json_rows=json_rows,
        parquet_rows=parquet_rows,
    )
    for path, sha in (
        ("legacy_common.py", "8a3758a87c4909a4bba1a97d4a2a522ef2b96e4c9260fc03ba605f00a63d4c1e"),
        ("legacy.py", "c2cfa7e22dd5c0b2d2395dc19e3986c37940660aa639c39f91ac0a1a4eb3faf3"),
    ):
        blob = (audit / path).read_bytes()
        require(sha256_bytes(blob) == sha, "unexpected November adapter")
        lines = blob.decode().splitlines()
        exec(
            "\n".join(
                s for s in lines if not s.startswith(("from w1a1_eagle", "from benchmarks.sources"))
            ),
            namespace,
        )
    for s in cfg["sources"]:
        kind = s["kind"]
        if kind == "swe-rebench":
            continue
        for row in namespace["ADAPTERS"][kind](pin(s["artifact"])):
            index.counts["legacy:" + kind] += 1
            if row["id"] in retained or bucket(["role", row["group"]], 9301) < 30:
                index.check(row, "November")
        print(kind, index.counts["legacy:" + kind], flush=True)
    for kind, n in previous["legacy"].items():
        if kind != "swe-rebench":
            require(index.counts["legacy:" + kind] == n, "legacy adapter drift")


def boundaries(index, root, cfg, raw, deny):
    for row in raw.values():
        index.check(row, "original")
    broad = root / "broad-1227/data"
    for path in (
        root / "nvfp4-qualification-1227/dev.jsonl",
        broad / "bank/bank.jsonl",
        broad / "mix/bank.jsonl",
        root / "overnight-1226/final/bank/bank.jsonl",
    ):
        for row in json_rows(path):
            index.check(row, "prior")
    for _, _, r in candidates(cfg, root):
        if r["id"] in deny or bucket(["role", r.get("split", r["group"])], 9301) < 30:
            index.check(r, "prior-source")
    for ref in cfg["gate"]:
        for i, r in enumerate(json_rows(pin(ref))):
            index.compare(r["text"], str(i), "protected")
    for name in (
        "release/onebit-compare/screen/workload.json",
        "update-gate/frozen/workloads/agentic-replay.json",
    ):
        for r in read_json(root / name)["tasks"]:
            if r["category"] == "agentic" or r["ancestry"]["source"] == "swe-rebench":
                for t in comparison_texts(r | {"source": "swe-rebench"}):
                    index.compare(t, r["id"], "agent-gate")
    for name in ("qualitative", "throughput_8k", "throughput_16k"):
        for i, row in enumerate(
            parquet_rows(root / "update-gate/inputs" / name / "resolved.parquet", ["turns"])
        ):
            index.counts["speed-rows"] += 1
            for t in row["turns"]:
                index.compare(t, str(i), "speed")
    require(
        index.counts["speed-rows"] == 3952 and index.counts["protected"] == 8739,
        "incomplete gate scan",
    )
    issues = set()
    swe = next(s for s in cfg["sources"] if s["kind"] == "swe-rebench")
    for row in parquet_rows(
        pin(swe["artifact"]),
        ["instance_id", "repo", "trajectory.list.element.content", "trajectory.list.element.role"],
    ):
        index.counts["trajectories"] += 1
        instance = row["instance_id"]
        if instance in issues:
            continue
        issues.add(instance)
        family = "repository:" + row["repo"].lower()
        if family in deny or bucket(["role", family], 9301) < 30:
            msg = next(m for m in row["trajectory"] if m["role"] == "user")
            for text in comparison_texts(dict(source="swe-rebench", messages=[msg])):
                index.compare(text, instance, "reserved-issue")
    require(len(issues) == 6306 and index.counts["trajectories"] == 67074, "incomplete issue scan")


def scan(root, folder, part):
    cfg, _, _, _, deny = inputs(root)
    path = folder / "proposed.json"
    prior = read_json(path)
    index = Overlaps(prior["proposals"])
    if part == "legacy":
        historical(index, root, cfg)
    elif part == "boundaries":
        boundaries(index, root, cfg, prior["raw"], deny)
    else:
        raise ValueError("unknown check")
    conflicts = {k: sorted(v) for k, v in index.conflicts.items()}
    print(part, index.counts, len(conflicts))
    write_json(
        folder / (part + ".json"),
        dict(proposals=sha256_file(path), counts=index.counts, conflicts=conflicts),
    )


def assign(original, accepted, proposals, blocked):
    fresh = [p["final"] for p in proposals if p["final"]["id"] not in blocked]
    allowed = {r["id"]: r for r in original if r["id"] in accepted}
    used = set().union(*(names(row) for row in original))
    seeds = {r["sampling"]["seed"] for r in original if "sampling" in r}
    replacements = {}
    for old in original:
        if old["id"] in allowed:
            continue

        def preference(r, old=old):
            return (
                r["source"] != old["source"],
                r["convention"] != old["convention"],
                abs(r["input_tokens"] - old["input_tokens"]),
                r["id"],
            )

        for row in sorted(fresh, key=preference):
            if (row["category"], row["thinking"], "sampling" in row) != (
                old["category"],
                old["thinking"],
                "sampling" in old,
            ):
                continue
            if names(row) & used:
                continue
            if "sampling" in row and row["sampling"]["seed"] in seeds:
                continue
            used.update(names(row))
            if "sampling" in row:
                seeds.add(row["sampling"]["seed"])
            replacements[old["id"]] = row["id"]
            allowed[row["id"]] = row | dict(order=old["order"])
            break
    variants = {}
    for row in fresh:
        k = row["id"]
        if k not in accepted:
            continue
        prev = allowed[k]
        if names(row) & (used - names(prev)):
            continue
        require(
            row["group"] == prev["group"] and row["token_sha256"] != prev["token_sha256"],
            "variant family mismatch",
        )
        if row["source"] == "swe-rebench":
            require(history(prev) > 0 and not history(row), "invalid issue contrast")
        else:
            require(row["source"] == "oasst2" and history(row) == 1, "invalid human contrast")
        variants[k] = row | dict(
            order=prev["order"],
            parent_id=k,
            id=k + "-variant",
            aliases=sorted({*row["aliases"], k}),
        )
        used.update(names(variants[k]))
    return list(allowed.values()), replacements, variants


def coverage(rows):
    counts = defaultdict(Counter)
    for r in rows:
        n = r["input_tokens"]
        seen = history(r)
        for dim, value in (
            ("total", "all"),
            ("domain", r["category"]),
            ("source", r["source"]),
            ("subtype", r["subtype"]),
            ("history", str(seen)),
            ("input_lower_bound", str(max(k for k in (0, 128, 512, 2048, 8192) if k <= n))),
            ("thinking", str(r["thinking"])),
            ("sampling", "sampled" if "sampling" in r else "greedy"),
            ("convention", r["convention"]),
            ("license", r.get("source_license", r["license"])),
        ):
            counts[dim + "/" + value].update(
                rows=1,
                input_tokens=n,
                answer_budget=r["output_cap"],
                sampled=int("sampling" in r),
                thinking=int(r["thinking"]),
                with_history=int(seen > 0),
            )
    return counts


def shard_plan(writer, ordered):
    size = writer["shard_records"]
    plan = []
    for start in range(0, len(ordered), size):
        batch = ordered[start : start + size]
        ids = [r["id"] for r in batch]
        plan.append(
            dict(
                first=start,
                count=len(batch),
                ids=ids,
                binding=shard_binding(writer, ids),
                max_tokens=sum(r["input_tokens"] + r["output_cap"] for r in batch),
            )
        )
    return plan


def publish(out, writer, rows, blocked, purpose, tokenizer):
    out.mkdir()
    path = write_json(
        out / "protection.json",
        dict(schema="bank-protection-v1", identities=sorted(blocked)),
        indent=None,
    )
    protection = file_ref(path, out)
    identity = digest(sorted(blocked))
    staged = [
        screen_row(r | dict(protection=protection), writer["target"]["sha256"], identity, purpose)
        for r in rows
    ]
    bank = out / "train.jsonl"
    atomic_write_bytes(bank, b"".join(canonical_json(r) for r in staged))
    spec = writer | dict(count=len(rows), bank=file_ref(bank, out))
    write_json(out / "writer.json", spec)
    ordered, deny = load_bank(bank, "train", spec["seed"], spec["order_seed"])
    require(len(ordered) == len(rows) > 0 and deny == blocked, "reloaded bank mismatch")
    for row in ordered:
        item = prepared(row, tokenizer, spec["seed"])
        require(
            len(item.prompt) + item.cap <= spec["slot_context"]
            and 0 <= min(item.prompt) <= max(item.prompt) < 248320,
            "input bounds",
        )
    plan = shard_plan(spec, ordered)
    write_json(
        out / "plan.json",
        dict(writer=file_ref(out / "writer.json", out), shards=plan, coverage=coverage(rows)),
    )
    return file_ref(out / "plan.json", out.parent)


def build(root, folder, out):
    cfg, writer, original, accepted, deny = inputs(root)
    for name, expected in SCAN_PINS.items():
        require(sha256_file(folder / name) == expected, "changed candidate scan " + name)
    proposed = read_json(folder / "proposed.json")
    blocked = set()
    for name in ("legacy", "boundaries"):
        check = read_json(folder / (name + ".json"))
        require(check["proposals"] == SCAN_PINS["proposed.json"], "stale overlap results")
        blocked.update(check["conflicts"])
    base, replaced, variants = assign(original, accepted, proposed["proposals"], blocked)
    print(
        "Eligible",
        len(base),
        "replacements",
        len(replaced),
        "variants",
        Counter(r["source"] for r in variants.values()),
    )
    full = balanced(base, 9407)
    calibration, fit = full[:32], full[32:]
    reserved = set().union(*(names(r) for r in calibration))
    swaps = {r["id"]: variants[r["id"]] for r in fit if r["id"] in variants}
    fit_names = set().union(*(names(r) for r in [*fit, *swaps.values()]))
    require(
        not fit_names & reserved and not (fit_names | reserved) & deny, "family or role collision"
    )
    for r in [*base, *swaps.values()]:
        require(eligible(r, cfg) and not sensitive_text(r), "unsafe row")
        if r["source"] == "wildchat":
            require([m["role"] for m in r["messages"]] == ["user"], "unexpected WildChat history")
    out.mkdir(parents=True, exist_ok=False)
    plans = {}
    with Tokenizer(pin(writer["tokenizer"]), pin(writer["target"]), out / "tokenizer.log") as tok:
        pin(writer["binary"])
        for tag, rows in (
            ("control", fit),
            ("calibration", calibration),
            ("swaps", list(swaps.values())),
        ):
            cal = tag == "calibration"
            plans[tag] = publish(
                out / tag,
                writer,
                rows,
                deny | (fit_names if cal else reserved),
                "calibration" if cal else "fit",
                tok,
            )
            print(tag, len(rows), plans[tag]["sha256"])
    pin(writer["target"])
    draws = []
    order = balanced(fit, 122701)
    for draw in (0, 1):
        subset = order[draw::2]
        arms = {}
        for lane, source in (("control", None), ("human", "oasst2"), ("issue", "swe-rebench")):
            rows = [
                swaps[r["id"]] if r["id"] in swaps and r["source"] == source else r for r in subset
            ]
            arms[lane] = dict(ids=[r["id"] for r in rows], coverage=coverage(rows))
        draws.append(arms)
    manifest = dict(
        schema="nvfp4-train-screen-v1",
        purpose="review only",
        inputs=PINS,
        scan=SCAN_PINS,
        plans=plans,
        coverage=coverage(base),
        replacements=replaced,
        unfilled=sorted({r["id"] for r in original} - accepted - replaced.keys()),
        variant_source={k: r["source"] for k, r in swaps.items()},
        draws=draws,
        seeds=[8101, 8102],
        calibration=dict(sequences=32, windows=8, seed=8100),
        selection_seed=cfg["seed"],
    )
    print("manifest", file_ref(write_json(out / "manifest.json", manifest)))


def verify(root, out, manifest_hash):
    cfg, writer, original, accepted, deny = inputs(root)
    for key in ("target", "binary", "tokenizer"):
        pin(writer[key])
    for ref in (
        cfg["gate"]
        + [s["artifact"] for s in cfg["sources"]]
        + read_json(root / "data-followup-1227/selection.json")["companions"]
    ):
        pin(ref)
    path = out / "manifest.json"
    require(sha256_file(path) == manifest_hash, "wrong review manifest")
    manifest = read_json(path)
    require(manifest["inputs"] == PINS and manifest["scan"] == SCAN_PINS, "wrong review version")
    groups = {}
    bank_rows = {}
    for tag, ref in manifest["plans"].items():
        plan = read_json(pin(ref, out))
        folder = out / tag
        spec = read_json(pin(plan["writer"], folder))
        require(
            spec == writer | dict(bank=spec["bank"], count=spec["count"]), "changed target policy"
        )
        bank = pin(spec["bank"], folder)
        rows, protection = load_bank(bank, "train", spec["seed"], spec["order_seed"])
        require(
            deny <= protection
            and len(rows) == spec["count"]
            and plan["shards"] == shard_plan(spec, rows),
            "changed roster",
        )
        require(plan["coverage"] == coverage(rows), "coverage mismatch")
        bank_rows[tag] = {r["id"]: r for r in rows}
        groups[tag] = set().union(*(names(r) for r in rows))
        print(tag, len(rows), len(protection), len(plan["shards"]))
    require(not groups["calibration"] & (groups["control"] | groups["swaps"]), "calibration leak")
    control = bank_rows["control"]
    swaps = bank_rows["swaps"]
    held = bank_rows["calibration"]
    base = control | held
    require(
        set(base) == accepted | set(manifest["replacements"].values()) and len(held) == 32,
        "unexpected population",
    )
    prior = {r["id"]: r for r in original}
    require(
        all(base[k]["token_sha256"] == prior[k]["token_sha256"] for k in accepted),
        "changed original",
    )
    for k, new in manifest["replacements"].items():
        old, replacement = prior[k], base[new]
        require(
            k not in accepted
            and old["category"] == replacement["category"]
            and old["thinking"] == replacement["thinking"]
            and ("sampling" in old) == ("sampling" in replacement),
            "unmatched replacement",
        )
    fit_ids = [k for draw in manifest["draws"] for k in draw["control"]["ids"]]
    require(
        len(set(fit_ids)) == len(fit_ids) and set(fit_ids) == control.keys(), "overlapping draws"
    )
    variants = {r["parent_id"]: r for r in swaps.values()}
    require(
        len(variants) == len(swaps) and variants.keys() <= control.keys(), "invalid variant family"
    )
    for draw in manifest["draws"]:
        for lane, source in (("human", "oasst2"), ("issue", "swe-rebench")):
            for k, v in zip(draw["control"]["ids"], draw[lane]["ids"], strict=True):
                ref = control[k]
                row = variants.get(k, ref) if ref["source"] == source else ref
                require(
                    row["id"] == v
                    and all(
                        row.get(field) == ref.get(field)
                        for field in (
                            "source",
                            "source_sha256",
                            "group",
                            "split",
                            "category",
                            "subtype",
                            "thinking",
                            "sampling",
                            "output_cap",
                            "convention",
                        )
                    ),
                    "unmatched treatment",
                )
    print("verified", manifest_hash)
    return manifest


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["prepare", "legacy", "boundaries", "build", "verify"])
    cli.add_argument("root", type=Path)
    cli.add_argument("directory", type=Path)
    cli.add_argument("extra", nargs="?")
    args = cli.parse_args()
    root = args.root.resolve()
    folder = args.directory.resolve()
    if args.action == "prepare":
        prepare(root, folder)
    elif args.action == "build":
        build(root, folder, Path(args.extra).resolve())
    elif args.action == "verify":
        verify(root, folder, args.extra)
    else:
        scan(root, folder, args.action)


SCAN_PINS = {
    "boundaries.json": "532b3c57f895b1c7f1f3bf3cf74982b201658bf518e3c6afa8ff1cd95dfbf625",
    "legacy.json": "6e772a5d6f908bf6f6bb43556c22ba5c3c33e6929577ec24eea448048284366f",
    "proposed.json": "06f854414ce628068653ee580a41f1cf7299e2c0f1099b3cafc0bfc38a8db8e3",
}

if __name__ == "__main__":
    main()
