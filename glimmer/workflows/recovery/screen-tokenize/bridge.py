import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import audit
from prompts import HERE, SLOT, TOKENIZER, Official, encode, require, too_long

from bitdraft.data import overlap, protection
from bitdraft.data.writer import load_bank, stream_aliases
from bitdraft.io import (
    canonical_json,
    file_ref,
    integer,
    parse_json,
    read_json,
    record,
    sha256_bytes,
    sha256_file,
    string,
)

DRAWS = {"draw_a": (0, 1), "draw_b": (1, 2), "subset_c": (0, 3), "screen": (0, 10)}
AUDIT = audit.HERE / "provisional-v1"


def pins():
    for root, manifest in (
        (HERE, HERE / "dependencies.sha256"),
        (audit.ART.parent, audit.HERE / "dependencies.sha256"),
    ):
        for line in manifest.read_text().splitlines():
            digest, path = line.split()
            require(sha256_file(root / path) == digest, f"changed dependency {path}")


def lines(path):
    with path.open("rb") as f:
        for line in f:
            yield record(parse_json(line.decode()))


def mix(rows):
    return dict(
        rows=len(rows),
        categories=Counter(r["category"] for r in rows),
        sources=Counter(r["source"] for r in rows),
        thinking=sum(r["thinking"] for r in rows),
        sampled=sum("sampling" in r for r in rows),
    )


def describe(rows):
    lengths = sorted(r["input_tokens"] for r in rows)
    return mix(rows) | dict(
        conventions=Counter(r["convention"] for r in rows),
        input_sum=sum(lengths),
        input_p95=lengths[(95 * len(rows) - 1) // 100],
        input_max=lengths[-1],
        cap_sum=sum(r["output_cap"] for r in rows),
        max_total=max(r["input_tokens"] + r["output_cap"] for r in rows),
        overlength=sum(r["input_tokens"] + r["output_cap"] > SLOT for r in rows),
    )


def check_report(folder, draw, digest, spec, meta):
    path = draw / "report.json"
    require(sha256_file(path) == digest, "audit report pin mismatch")
    report = read_json(path)
    prod = spec["production"]
    unit = prod["stage_size"]
    n = unit * prod["stages"]
    cal = sum(prod["calibration_quotas"].values())
    require(
        report["status"] == "provisional_review_only"
        and report["isolation_certified"] is False
        and report["code"] == sha256_file(Path(audit.__file__))
        and report["seed"] == audit.SEED
        and report["gaps"] == audit.GAPS
        and all(report[k] == v for k, v in meta.items()),
        "unexpected audit status, coverage or pins",
    )
    for key in ("result.json", "protection.json", "calibration.jsonl", "train-100k.jsonl"):
        require(sha256_file(folder / key) == report["bank"][key], f"bank drift {key}")
    result = read_json(folder / "result.json")
    require(
        result["schema"] == "provisional-bank-result-v1"
        and result["isolation_certified"] is False
        and result["gsm8k_excluded_for_heldout24_safety"] is True
        and result["tokenization"] == "target-independent-provisional"
        and result["stage_size"] == unit
        and result["stages"] == prod["stages"]
        and result["train"] == n == report["audit"]["train"]["rows"]
        and result["calibration"] == cal == report["audit"]["cal"]["rows"]
        and all(result[f"audit_{k}_status"] == "passed_provisional" for k in ("100k", "500k")),
        "incomplete bank",
    )
    path = draw / "quarantine.jsonl"
    require(sha256_file(path) == report["quarantine_sha256"], "quarantine drift")
    denied = {"train": set(), "cal": set(), "draw": set()}
    for entry in lines(path):
        role = entry["role"]
        index = integer(entry["offset" if role == "draw" else "ordinal"])
        require(
            entry["flags"]
            and index not in denied[role]
            and (index >= 0 if role == "draw" else 1 <= index <= (cal if role == "cal" else n)),
            "invalid quarantine index",
        )
        denied[role].add(index)
    require(
        all(len(denied[k]) == report["audit"][k]["rejected"] for k in ("train", "cal"))
        and len(denied["draw"]) == report["audit"].get("draw", {}).get("related", 0),
        "quarantine count mismatch",
    )
    screen = (draw / "screen.jsonl").read_bytes().splitlines(keepends=True)
    require(len(screen) == 10 * unit, "screen count")
    rows = [record(parse_json(line.decode())) for line in screen]
    for name, (a, b) in DRAWS.items():
        data = b"".join(screen[a * unit : b * unit])
        require(
            (draw / (name + ".jsonl")).read_bytes() == data
            and report["outputs"][name]
            == dict(mix(rows[a * unit : b * unit]), sha256=sha256_bytes(data)),
            f"audit membership or digest mismatch {name}",
        )
    return report, denied, rows


def pool_index(folder, report, denied, rows, unit, need_pool):
    expected = {}
    for r in rows:
        ordinal = integer(r["stage"]) * unit + integer(r["order"]) + 1
        require(ordinal not in expected and 0 <= r["order"] < unit, "duplicate stage position")
        expected[ordinal] = sha256_bytes(canonical_json(r))
    pool = defaultdict(list)
    full = hashlib.sha256()
    offsets = denied["draw"].copy()
    with (folder / "train.jsonl").open("rb") as f:
        for ordinal, line in enumerate(f, 1):
            pos = f.tell() - len(line)
            full.update(line)
            require(
                not (ordinal in denied["train"] and pos in offsets),
                "overlapping quarantine entries",
            )
            if ordinal in denied["train"] or pos in offsets:
                require(ordinal not in expected, "quarantined selection")
                offsets.discard(pos)
                continue
            if ordinal in expected:
                require(sha256_bytes(line) == expected.pop(ordinal), "screen does not match bank")
            elif need_pool:
                row = json.loads(line)
                key = (row["category"], row["thinking"], "sampling" in row)
                pool[key].append(
                    (
                        audit.digest(audit.SEED + "|" + row["id"]),
                        pos,
                        ordinal,
                        hashlib.sha256(line).digest(),
                    )
                )
    require(
        not offsets and not expected and full.hexdigest() == report["bank"]["train.jsonl"],
        "bank hash, ordinals or draw offsets disagree",
    )
    for values in pool.values():
        values.sort(reverse=True)
    return pool


class Admission:
    def __init__(self, folder, guard, report, denied, tok, spec):
        self.guard = guard
        self.spec = spec
        self.tok = tok
        self.families = set()
        self.spans = set()
        self.identities = {}
        self.seen = set()
        self.cal = []
        protection_file = read_json(folder / "protection.json")
        require(
            protection_file["schema"] == "provisional-bank-protection-v1"
            and protection_file["isolation_certified"] is False,
            "invalid bank protection",
        )
        names = {string(n).strip() for n in protection_file["identities"]}
        require("heldout24" in names, "missing heldout protection")
        self.protected = names.copy()
        for index, raw in enumerate(lines(folder / "calibration.jsonl"), 1):
            flags, _ = guard.check(raw, True)
            require(bool(flags) == (index in denied["cal"]), "calibration quarantine mismatch")
            require(
                protection.source_names(raw) | {raw["prompt_sha256"]} <= names,
                "calibration missing from bank protection",
            )
            if "control" in flags:
                rendered = tok.render(
                    raw["messages"], raw["tools"], reasoning_effort="high" if raw["thinking"] else "low"
                )
                tokens = list(tok.tokenize(rendered))
                token_hash = protection.canonical_identity({"tokens": tokens})
                keys = protection.source_names(raw, rendered) | {token_hash, raw["prompt_sha256"]}
                row = dict(id=raw["id"], input_tokens=len(tokens), token_sha256=token_hash)
            else:
                row, keys = encode(raw, tok, spec)
            self.protected.update(keys)
            self.cal.append(
                dict(
                    id=row["id"],
                    token_sha256=row["token_sha256"],
                    input_tokens=row["input_tokens"],
                    flags=flags,
                )
            )
        require(len(self.cal) == report["audit"]["cal"]["rows"], "calibration size")
        guard.ids.update(k for n in self.protected for k in overlap.aliases(n))
        self.protected.update(guard.ids)

    def admit(self, raw, *, reserve=False):
        row, keys = encode(raw, self.tok, self.spec)
        require(keys.isdisjoint(self.protected), "protected token or rendered identity")
        families = overlap.identities(row) | keys
        related = set()
        for text in audit.bank.comparison_texts(row):
            tokens = audit.words(text)
            if len(tokens) >= 4:
                related.add(hash(tuple(tokens)))
            related.update(audit.windows(tokens, 24))
        if not self.families.isdisjoint(families) or not self.spans.isdisjoint(related):
            require(reserve, "related screen rows")
            return None, "related"
        if reserve and too_long(row, self.spec):
            return None, "overlength"
        flags, _ = self.guard.check(raw)
        require(not flags, f"audit mismatch for {raw['id']} {flags}")
        protection.admit_same_purpose_identities(
            row | dict(aliases=stream_aliases(row)),
            row["token_sha256"],
            self.identities,
            self.seen,
            self.protected,
            include_messages=True,
        )
        self.families.update(families)
        self.spans.update(related)
        return row, None


def fill(folder, pool, admission, before, slots, unit):
    after = before.copy()
    changes = []
    skips = Counter()
    pending = []
    with (folder / "train.jsonl").open("rb") as f:

        def take(i, keys):
            old = before[i]
            for key in keys:
                while pool[key]:
                    rank, pos, ordinal, digest = pool[key].pop()
                    f.seek(pos)
                    line = f.readline()
                    require(hashlib.sha256(line).digest() == digest, "candidate drift")
                    raw = record(parse_json(line.decode()))
                    require(
                        (raw["stage"], raw["order"]) == divmod(ordinal - 1, unit)
                        and (raw["category"], raw["thinking"], "sampling" in raw) == key
                        and rank == audit.digest(audit.SEED + "|" + raw["id"]),
                        "candidate position",
                    )
                    row, reason = admission.admit(raw, reserve=True)
                    if reason:
                        skips[reason] += 1
                        continue
                    after[i] = row
                    changes.append(
                        dict(
                            slot=i + 1,
                            removed=old["id"],
                            added=row["id"],
                            old_input=old["input_tokens"],
                            new_input=row["input_tokens"],
                            bank_ordinal=ordinal,
                            old_category=old["category"],
                            new_category=row["category"],
                            old_source=old["source"],
                            new_source=row["source"],
                            category_changed=row["category"] != old["category"],
                            sampled_changed=("sampling" in old) != ("sampling" in row),
                        )
                    )
                    return True
            return False

        for i in slots:
            old = before[i]
            keys = [
                (old["category"], old["thinking"], s)
                for s in ("sampling" in old, "sampling" not in old)
            ]
            if not take(i, keys):
                pending.append(i)
        for i in pending:
            old = before[i]
            keys = sorted(
                (k for k in pool if k[1] == old["thinking"]),
                key=lambda k: (k[2] != ("sampling" in old), -len(pool[k]), k),
            )
            require(take(i, keys), f"no eligible replacement for slot {i + 1}")
    return after, sorted(changes, key=lambda x: x["slot"]), skips


def publish(out, admission, before, after, changes, skips, unit, report, digest):
    prot = out / "protection.json"
    prot.write_bytes(
        canonical_json(
            dict(
                schema="bank-protection-v1",
                identities=sorted(admission.protected),
                isolation_certified=False,
            )
        )
    )
    ref = file_ref(prot, out)
    (out / "calibration-reserve.json").write_bytes(
        canonical_json(
            dict(
                schema="review-only-calibration-reserve-v1",
                isolation_certified=False,
                calibration_sha256=report["bank"]["calibration.jsonl"],
                reserved=admission.cal,
                additional_fit_exclusions=sorted(admission.families),
            )
        )
    )
    final = [
        r
        | dict(
            bank_stage=r["stage"],
            bank_order=r["order"],
            stage=i // unit,
            order=i % unit,
            protection=ref,
            isolation_certified=False,
        )
        for i, r in enumerate(after)
    ]
    summaries = {}
    for name, (a, b) in DRAWS.items():
        path = out / (name + ".jsonl")
        part = final[a * unit : b * unit]
        with path.open("wb") as f:
            for row in part:
                f.write(canonical_json(row))
        loaded, protected = load_bank(path, "train", 0, order="bank", first=0, count=len(part))
        require(protected == admission.protected and loaded == part, f"writer load mismatch {name}")
        summaries[name] = dict(
            before=describe(before[a * unit : b * unit]),
            after=describe(loaded),
            replaced=sum(a * unit < e["slot"] <= b * unit for e in changes),
        )
        if name == "screen":
            with (out / "prompt-ids.jsonl").open("wb") as f:
                for row in loaded:
                    tok = admission.tok
                    text = tok.render(
                        row["messages"], row["tools"], reasoning_effort=row["reasoning_effort"]
                    )
                    ids = tok.tokenize(text)
                    tok.verify(row, ids)
                    require(not too_long(row, admission.spec), "oversize after replacement")
                    f.write(
                        canonical_json(
                            dict(id=row["id"], tokens=ids, token_sha256=row["token_sha256"])
                        )
                    )
    result = dict(
        schema="glimmer-token-review-v1",
        status="provisional_review_only",
        isolation_certified=False,
        generation_approved=False,
        calibration_released=False,
        upstream_gaps=report["gaps"],
        audit_sha256=digest,
        audit_code=report["code"],
        upstream_shortfalls=report["quota_shortfalls"],
        bank=report["bank"],
        seed=audit.SEED,
        tokenizer_sha256=TOKENIZER,
        template_sha256=admission.tok.template_sha256,
        current_date=None,
        cutoff_date=admission.tok.cutoff_date,
        slot_context=SLOT,
        reasoning={"false": "low", "true": "high"},
        calibration_reserved=len(admission.cal),
        calibration_flagged=sum(bool(c["flags"]) for c in admission.cal),
        audit_pins=report.get("pins", {}),
        code={
            k: sha256_file(HERE / k)
            for k in ("bridge.py", "prompts.py", "dependencies.sha256", "run")
        },
        files={p.name: file_ref(p, out) for p in sorted(out.iterdir())},
        draws=summaries,
        changes=changes,
        reserve_skips=skips,
    )
    (out / "review.json").write_bytes(canonical_json(result))
    return result


def build(folder, draw, out, digest, spec, guard, meta, tok):
    require(
        out.parent.resolve().is_relative_to(HERE) and not out.exists(), "new local output required"
    )
    report, denied, rows = check_report(folder, draw, digest, spec, meta)
    unit = spec["production"]["stage_size"]
    admission = Admission(folder, guard, report, denied, tok, spec)
    before = [admission.admit(raw)[0] for raw in rows]
    slots = [i for i, row in enumerate(before) if too_long(row, spec)]
    pool = pool_index(folder, report, denied, rows, unit, bool(slots))
    after, changes, skips = fill(folder, pool, admission, before, slots, unit)
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        staging = Path(temp) / "partial"
        staging.mkdir()
        result = publish(staging, admission, before, after, changes, skips, unit, report, digest)
        staging.rename(out)
    return result


def compare(left, right):
    require(
        {p.name for p in left.iterdir()} == {p.name for p in right.iterdir()}, "unexpected files"
    )
    for p in left.iterdir():
        require(sha256_file(p) == sha256_file(right / p.name), f"replay mismatch {p.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "verify"])
    parser.add_argument("name")
    parser.add_argument("audit_sha256")
    args = parser.parse_args()
    require(
        os.environ.get("PYTHONHASHSEED") == "0" and not os.environ.get("CUDA_VISIBLE_DEVICES"),
        "use the CPU run wrapper",
    )
    require(
        Path(args.name).name == args.name and args.name not in ("", "..", "."),
        "local name required",
    )
    target = HERE / args.name
    require(
        not target.is_symlink()
        and (target.is_dir() if args.action == "verify" else not target.exists()),
        "invalid output",
    )
    pins()
    require((AUDIT / "report.json").is_file(), "no completed audit report")
    require(sha256_file(AUDIT / "report.json") == args.audit_sha256, "audit pin mismatch")
    guard, meta = audit.load()
    spec = read_json(audit.SPEC)
    tok = Official()
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        out = target if args.action == "build" else Path(temp) / "replay"
        review = build(audit.BANK, AUDIT, out, args.audit_sha256, spec, guard, meta, tok)
        if args.action == "verify":
            compare(out, target)
    print(
        json.dumps(
            dict(
                status=review["status"],
                action=args.action,
                isolation_certified=False,
                draws=review["draws"],
                review_sha256=sha256_file(target / "review.json"),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
