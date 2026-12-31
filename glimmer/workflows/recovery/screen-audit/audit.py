import ast
import hashlib
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE.parents[1]
sys.path.insert(0, str(ART.parent))
from bitdraft.data import bank, isolation, overlap, protection, sources
from bitdraft.io import canonical_json, sha256_file

BANK = ART / "recovery/bank/provisional-500k"
SPEC = ART / "recovery/bank/reconstructed-500k-spec-no-gsm8k-template.json"
SEED = "glimmer-provisional-20261231-v1"
BLOCK = re.compile(r"gsm8k|dolly|mbpp|wildchat|commitpack|heldout24|suitedev|suite13dev")
GAPS = [
    "Missing opaque heldout24 and legacy freeze digests, early natural replay confirmation",
    "Incomplete bank-v8, retrain DEV, private panels, agentic tasks and repository lineage",
    "Missing split-audit, original Suite13 private ledgers, ref2, ranking and full historical banks",
    "Keep all 52 historical suite DEV and 15 removed private DEV quarantined. No historical clearance.",
    "No guarantee for paraphrases, translations, mirrors, unknown aliases, rights or sensitive data",
    "No target tokenization, history reconstruction, answer audit, calibration release or generation approval",
]


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def archive_names(path):
    names = set()
    removed = set()
    with tarfile.open(path, "r|gz") as archive:
        for m in archive:
            if not m.isfile() or not m.name.endswith((".py", ".md", ".sh", ".txt")):
                continue
            data = archive.extractfile(m).read().decode(errors="replace")
            names.update(re.findall(r"\b[a-z][a-z0-9-]{1,45}-[0-9a-f]{24}\b", data))
            if m.name.endswith("/bank-semantic/build_semantic_bank.py"):
                for node in ast.parse(data).body:
                    if isinstance(node, ast.AnnAssign) and node.target.id == "SEMANTIC_EIGHT":
                        rows = ast.literal_eval(node.value)
                        names.update(r[2] for r in rows)
                        names.update(r[2].split(":", 1)[1] for r in rows)
                    if (
                        isinstance(node, ast.Assign)
                        and getattr(node.targets[0], "id", "") == "PG19_SERIAL_BANNED_SUBSTRINGS"
                    ):
                        serial = ast.literal_eval(node.value)
            if m.name.endswith("/semantic-v2-history/07_build_v2_v3_deliverables.py"):
                removed.update(re.findall(r'dev_id="([^"]+-[a-f0-9]{24})"', data))
    tree = "f4ebbdc2-4ac4-45d8-986a-7a74afe97ca0"
    names.update([tree, "oasst2:" + tree, "oasst2-2bb7dce3c5e8e209f231034e-variant"])
    removed.update(
        [
            "orca-math-7c568989ae6882a114006b14",
            "nemotron-chat-25da1c4d3a08a5e165323bcb",
            "pg19-03fcd81d7a22c003465e1432",
        ]
    )
    if len(removed) != 15 or not removed <= names or len(rows) != 8 or not serial:
        raise ValueError("historical quarantine missing")
    return names, serial, sorted(removed)


def load():
    pins = {}
    for line in (HERE / "pins.sha256").read_text().splitlines():
        sha, name = line.split()
        if sha256_file(ART / name) != sha:
            raise ValueError(name)
        pins[name] = sha
    names, serial, removed = archive_names(ART / "minimal/research.tar.gz")
    counts = {"archived_literals_and_groups": len(names), "removed_dev": removed}
    texts = set()
    for name in pins:
        path = ART / name
        if name.endswith(("identities.json", "exclusions.json")):
            ids = json.loads(path.read_bytes())["identities"]
            counts[name] = len(ids)
            names.update(ids)
        elif name.endswith("texts.jsonl"):
            with path.open() as f:
                raw = [json.loads(line)["text"] for line in f]
            counts[name] = len(raw)
            texts.update(raw)
        elif name.endswith("_splits.json"):
            probes = json.loads(path.read_bytes())["probe"]
            counts[name] = len(probes)
            for item in probes:
                names.update(protection.family_identifiers(item["record"]))
                names.update((item["id"], item["group"]))
        elif name.startswith("suite13-public/suite13-"):
            suite = json.loads(path.read_bytes())
            counts[name] = len(suite["tasks"])
            for t in suite["tasks"]:
                names.update(isolation.identity_keys(t))
                texts.update(overlap.passages(t))
            for t in suite.get("authored_dev_dialogues", []):
                names.add(t["id"])
                texts.update((t["first_user"], t["second_user"]))
    counts.update(union_names=len(names), union_texts=len(texts))
    return Guard(names, texts, serial), dict(pins=pins, coverage=counts)


def words(text):
    return re.findall(r"[^\W_]+", re.sub(r"\d+", " NUM ", overlap.normalize(text)))


def windows(tokens, width):
    return (hash(tuple(tokens[i : i + width])) for i in range(len(tokens) - width + 1))


def keys(row):
    result = isolation.identity_keys(row) | bank.text_fingerprints(row) | {row["prompt_sha256"]}
    for name in protection.family_identifiers(row):
        if name.startswith(("oasst1:", "oasst2:")):
            result.add(overlap.normalize(name.split(":", 1)[1]))
    return result


def contents(row):
    return {
        s
        for s in overlap.passages(row) | bank.comparison_texts(row) | set(bank.user_turns(row))
        if s.strip()
    }


class Guard:
    def __init__(self, names, texts, serial=()):
        self.ids = {k for n in names for k in overlap.aliases(n)}
        self.serial = serial
        self.index = overlap.Index()
        self.runs = {}
        self.templates = {}
        self.seen = set()
        for text in sorted(texts):
            self.add(text, "eval:" + digest(text)[:16])

    def add(self, text, label):
        self.index.add(label, {"text": text})
        tokens = words(text)
        if len(tokens) >= 4:
            self.templates.setdefault(tuple(tokens), label)
        for key in windows(tokens, 16):
            self.runs.setdefault(key, label)

    def check(self, row, calibration=False):
        flags = set()
        refs = set()
        normalized = overlap.normalize(json.dumps(row, ensure_ascii=False))
        if protection.has_heldout_record_identity(row) or BLOCK.search(
            re.sub(r"[\W_]", "", normalized)
        ):
            flags.add("blocked_marker")
        if sources.is_excluded_13_train_source(row["source"], row["repository"]):
            flags.add("excluded_source")
        if row["source"] == "pg19" and any(
            s in overlap.normalize(row["group"]) for s in self.serial
        ):
            flags.add("serial_work")
        if (
            sources.has_control_tokens(row["messages"], row["tools"])
            or "<|" in normalized
            or "|>" in normalized
            or "<image>" in normalized
            or "<video>" in normalized
            or sources.has_control_tokens([], row.get("source_tools", []))
        ):
            flags.add("control")
        if any(
            m["role"] == "tool" and not (m.get("name") or m.get("tool_call_id"))
            for m in row["messages"]
        ):
            flags.add("unrenderable_tool")
        if (
            protection.sensitive_text(row)
            or protection.sensitive_field(row)
            or protection.sensitive_field(normalized)
        ):
            flags.add("sensitive")
        if (
            row["role"] != "train"
            or row["ancestry"] != "verified"
            or row["convention"] not in ("native", "markdown", "json")
        ):
            flags.add("policy")
        if row["source"] in protection.TOOL_SCHEMA_SOURCES:
            protection.check_tool_families(row)
        if (
            not row["source_license"].strip()
            or row["source_license"].strip() in bank.AMBIGUOUS_LICENSES
        ):
            flags.add("license")
        if (
            protection.canonical_identity(
                {k: row[k] for k in ("messages", "tools", "thinking", "convention")}
            )
            != row["prompt_sha256"]
        ):
            raise ValueError("prompt digest mismatch")
        names = keys(row)
        if names & self.ids:
            flags.add("protected_identity")
            refs.update("id:" + digest(n)[:16] for n in names & self.ids)
        texts = contents(row)
        strict = {
            k
            for n in protection.source_names(row)
            if not protection.is_family_alias(row["source"], n, row["aliases"])
            for k in overlap.aliases(n)
        }
        strict.update(
            overlap.normalize(row[k]) for k in ("id", "group", "source_key", "prompt_sha256")
        )
        strict.update(
            "text:" + digest(overlap.normalize(t))
            for t in bank.comparison_texts(row) | set(bank.user_turns(row))
            if t.strip()
        )
        if not self.seen.isdisjoint(strict):
            flags.add("duplicate")
        self.seen.update(strict)
        for t in texts:
            if overlap.normalize(t) in self.index.docs:
                flags.add("exact")
                refs.update(self.index.owners[self.index.docs[overlap.normalize(t)]])
            tok = words(t)
            if tuple(tok) in self.templates:
                flags.add("template")
                refs.add(self.templates[tuple(tok)])
            for h in windows(tok, 16):
                if h in self.runs:
                    flags.add("word_span")
                    refs.add(self.runs[h])
                    break
            for label, reasons in self.index.matches({"text": t}).items():
                flags.update(reasons)
                refs.add(label)
        if calibration:
            self.ids.update(names)
            for t in sorted(texts):
                self.add(t, "cal:" + digest(row["id"])[:16])
        return sorted(flags), sorted(refs)[:8]


def run(folder, out, guard, meta, spec):
    prod = spec["production"]
    n = prod["stages"] * prod["stage_size"]
    cal = sum(prod["calibration_quotas"].values())
    result = json.loads((folder / "result.json").read_bytes())
    if (
        result["train"] != n
        or result["calibration"] != cal
        or any(result[f"audit_{k}_status"] != "passed_provisional" for k in ("100k", "500k"))
    ):
        raise ValueError("incomplete or failed bank")
    allowed = {
        (s["artifact"]["sha256"], s["repository"], s["revision"], s["license"])
        for s in spec["sources"]
    }
    out.mkdir(exist_ok=False)
    additional = json.loads((folder / "protection.json").read_bytes())["identities"]
    if not additional:
        raise ValueError("empty bank protection")
    train = folder / "train.jsonl"
    prefix = folder / "train-100k.jsonl"
    counts = defaultdict(Counter)
    pool = defaultdict(list)
    hashes = {p: sha256_file(folder / p) for p in ("result.json", "protection.json")}
    with (out / "quarantine.jsonl").open("wb") as q:
        for role, path, expected in (
            ("cal", folder / "calibration.jsonl", cal),
            ("train", train, n),
        ):
            if role == "train":
                guard.ids.update(k for n in additional for k in overlap.aliases(n))
            total = 0
            full = hashlib.sha256()
            partial = hashlib.sha256()
            with path.open("rb") as f:
                while line := f.readline():
                    total += 1
                    full.update(line)
                    if total <= 100000:
                        partial.update(line)
                    row = json.loads(line)
                    if (
                        row["source_sha256"],
                        row["repository"],
                        row["source_revision"],
                        row["license"],
                    ) not in allowed or row["revision"] != row["source_revision"]:
                        raise ValueError("unrecognized source pin")
                    flags, refs = guard.check(row, role == "cal")
                    scope = [role]
                    if role == "train" and total <= 100000:
                        scope.append("prefix")
                    for k in scope:
                        counts[k]["rows"] += 1
                        counts[k]["rejected"] += bool(flags)
                        counts[k].update(flags)
                    if flags:
                        q.write(
                            canonical_json(dict(role=role, ordinal=total, flags=flags, refs=refs))
                        )
                    elif role == "train":
                        rank = digest(SEED + "|" + row["id"])
                        pool[row["category"], row["thinking"]].append(
                            (rank, f.tell() - len(line), hashlib.sha256(line).digest())
                        )
                    if total % 10000 == 0:
                        print(role, total, counts[role]["rejected"], flush=True)
            if total != expected:
                raise ValueError("wrong row count")
            hashes[path.name] = full.hexdigest()
            if role == "train":
                if sha256_file(prefix) != partial.hexdigest():
                    raise ValueError("prefix drift")
                hashes[prefix.name] = partial.hexdigest()
        meta.update(
            bank=hashes,
            audit=counts,
            seed=SEED,
            isolation_certified=False,
            gaps=GAPS,
            status="audit_only",
            code=sha256_file(Path(__file__)),
        )
        report = out / "report.json"
        report.write_bytes(canonical_json(meta))
        weights = bank._apportion_thinking(
            spec["quotas"], spec["thinking"], prod["thinking_per_stage"], spec["seed"]
        )
        quotas = {}
        for cell, size in spec["quotas"].items():
            cat = cell.split("/")[0]
            quotas[cat, True] = weights[cell]
            quotas[cat, False] = size - weights[cell]
        for values in pool.values():
            values.sort(reverse=True)
        selected = []
        used = set()
        previous = set()
        shortages = Counter()
        with train.open("rb") as f:

            def take(key):
                while pool[key]:
                    rank, offset, sha = pool[key].pop()
                    f.seek(offset)
                    line = f.readline()
                    if hashlib.sha256(line).digest() != sha:
                        raise ValueError("bank drift")
                    row = json.loads(line)
                    families = overlap.identities(row)
                    related = set()
                    for text in bank.comparison_texts(row):
                        tokens = words(text)
                        if len(tokens) >= 4:
                            related.add(hash(tuple(tokens)))
                        related.update(windows(tokens, 24))
                    if not used.isdisjoint(families) or not previous.isdisjoint(related):
                        counts["draw"]["related"] += 1
                        q.write(canonical_json(dict(role="draw", offset=offset, flags=["related"])))
                        continue
                    used.update(families)
                    previous.update(related)
                    return rank, line
                return None

            for stage in range(10):
                block = []
                for key, need in sorted(quotas.items()):
                    for _ in range(need):
                        chosen = take(key)
                        if not chosen:
                            shortages[str(key)] += 1
                            for alt in sorted(
                                pool, key=lambda k: (k[1] != key[1], -len(pool[k]), k)
                            ):
                                chosen = take(alt)
                                if chosen:
                                    break
                        if not chosen:
                            raise ValueError("insufficient eligible rows")
                        block.append(chosen)
                selected.extend(line for _, line in sorted(block))
    unit = prod["stage_size"]
    outputs = {}
    for name, lines in {
        "draw_a": selected[:unit],
        "draw_b": selected[unit : 2 * unit],
        "subset_c": selected[: 3 * unit],
        "screen": selected,
    }.items():
        target = out / (name + ".jsonl")
        target.write_bytes(b"".join(lines))
        rows = [json.loads(line) for line in lines]
        outputs[name] = dict(
            rows=len(rows),
            sha256=sha256_file(target),
            categories=Counter(r["category"] for r in rows),
            thinking=sum(r["thinking"] for r in rows),
            sources=Counter(r["source"] for r in rows),
            sampled=sum("sampling" in r for r in rows),
        )
    meta.update(
        status="provisional_review_only",
        outputs=outputs,
        quota_shortfalls=shortages,
        quarantine_sha256=sha256_file(out / "quarantine.jsonl"),
    )
    report.write_bytes(canonical_json(meta))
    return meta


if __name__ == "__main__":
    if not (BANK / "result.json").is_file():
        raise SystemExit("Bank not finished. No draw.")
    guard, meta = load()
    print(run(BANK, HERE / "provisional-v1", guard, meta, json.loads(SPEC.read_bytes()))["outputs"])
