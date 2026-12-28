import fcntl
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from bitdraft.config import project_root
from bitdraft.data.overlap import Index, aliases, identities, passages
from bitdraft.data.protection import canonical_identity
from bitdraft.data.streams import shard_binding, verified_shard
from bitdraft.data.tokenizer import json_rows
from bitdraft.io import (
    Record,
    file_ref,
    integer,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
    write_json,
)

TARGET = "5447bdb8596601fa20f41e849da0a15fca7da389d3ffdab6d0aeb64634064fa5"
SNAPSHOT = "ac0075b9a8d571b9de30cc7a146960de20459e7264a044b92c3a83e02705452f"
POLICY = "isolation-1.3-v1"
CURRENT = project_root() / "artifacts/isolation13/current.json"
TEXTS = {
    "update-gate/frozen/gate-texts.jsonl": "41452242dc15f4bd007206da910fa620945e4b74c1e87c4f4904a0675f5b7083",
    "overnight-1226/protection/text.jsonl": "1bbd79fb1562e8c24040356b523bd55f78e1688b59fed8b18503be22dd0d8de3",
    "overnight-1226/frozen-original/text.jsonl": "b866c21588c61efe87ad7c83d4a7e500863b5a7b55e9fca4a8374135969566b2",
    "overnight-1226/bank1/extra.jsonl": "5801db2c2ea1ba9cff21b7e1c18310dfbc106476ddd4b724218f07f0e852a305",
}
GROUPS = ("banks", "dev", "workloads", "streams")


@lru_cache(maxsize=65536)
def _digest(path: Path, inode: int, modified: int, changed: int, size: int) -> str:
    return sha256_file(path)


def pinned(value: object, root: Path) -> Path:
    pin = record(value)
    if not re.fullmatch("[0-9a-f]{64}", string(pin.get("sha256"))):
        raise ValueError("missing isolation pin")
    path = resolve_ref(pin, root)
    stat = path.stat()
    if (
        pin.get("bytes", stat.st_size) != stat.st_size
        or _digest(path, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        != pin["sha256"]
    ):
        raise ValueError("isolation pin mismatch")
    return path


def inputs(spec: Path) -> dict[str, list[Path]]:
    raw = read_json(spec)
    if set(raw) != {"schema", "snapshot", *GROUPS} or raw["schema"] != POLICY:
        raise ValueError("invalid isolation specification")
    path = pinned(raw["snapshot"], spec.parent)
    if record(raw["snapshot"])["sha256"] != SNAPSHOT:
        raise ValueError("wrong isolation snapshot")
    files = {name: [pinned(v, spec.parent) for v in sequence(raw[name])] for name in GROUPS}
    if not files["banks"]:
        raise ValueError("empty training inventory")
    return files | {"snapshot": [path]}


class Decoder:
    def __init__(self, vocab: list[object]) -> None:
        visible = {*range(33, 127), *range(161, 173), *range(174, 256)}
        reverse = {chr(b): b for b in visible}
        reverse.update({chr(256 + i): b for i, b in enumerate(sorted(set(range(256)) - visible))})
        self.pieces = [bytes(reverse[c] for c in string(piece)) for piece in vocab]

    def decode(self, ids: list[object]) -> str:
        if any(not 0 <= integer(i) < len(self.pieces) for i in ids):
            raise ValueError("token outside pinned vocabulary")
        return b"".join(self.pieces[integer(i)] for i in ids).decode(errors="replace")


def stream_view(row: Record, decoder: Decoder) -> Record:
    stream = record(row["stream"])
    ids = sequence(stream["tokens"])
    n = integer(stream["prompt_tokens"])
    prompt = canonical_identity({"tokens": ids[:n]})
    if (
        not 1 <= n <= len(ids)
        or stream["id"] != row["id"]
        or row["role"] != "train"
        or stream["tokens_sha256"] != canonical_identity({"tokens": ids})
        or record(row["source_row"])["token_sha256"] != prompt
    ):
        raise ValueError("invalid isolation token stream")
    return row | {
        "prompt": decoder.decode(ids[:n]),
        "answer": decoder.decode(ids[n:]),
        "token_sha256": prompt,
        "tokens": ids[n:],
    }


def bench_rows(files: dict[str, list[Path]]) -> Iterator[tuple[str, Record]]:
    for path in files["workloads"]:
        panel = read_json(path)
        if panel.get("schema") != 1 or not sequence(panel["tasks"]):
            raise ValueError("empty or invalid workload")
        for value in sequence(panel["tasks"]):
            row = record(value)
            role = string(row["role"])
            if role not in {"dev", "confirmation", "public", "reference", "batch"}:
                raise ValueError("invalid benchmark role")
            string(row["id"])
            string(row["group"])
            if not sequence(row["messages"]):
                raise ValueError("empty benchmark")
            ancestry = record(row["ancestry"])
            if not re.fullmatch("[a-f0-9]{64}", string(ancestry.get("token_sha256"))):
                raise ValueError("benchmark token pin required")
            string(ancestry["source_key"])
            string(ancestry["source"])
            yield "import-" + role, row
    for path in files["dev"]:
        if not path.stat().st_size:
            raise ValueError("empty DEV bank")
        for row in json_rows(path):
            if row["role"] != "dev":
                raise ValueError("expected DEV only")
            yield "import-dev", row


def identity_hits(row: Record, excluded: set[str], suite: set[str]) -> dict[str, set[str]]:
    keys = identities(row)
    for text in passages(row):
        for variant in (text, " ".join(text.split())):
            keys.update([sha256_bytes(variant.encode()), canonical_identity({"text": variant})])
    result = {}
    if keys & excluded or any("heldout24" in k for k in keys):
        result["protected-ids"] = {"identity"}
    if keys & suite:
        result["suite-ids"] = {"identity"}
    return result


def audit(spec: Path, output: Path, review: Path | None = None, activate: bool = False) -> Record:
    files = inputs(spec)
    binding = canonical_identity([POLICY, read_json(spec)])
    snapshot = files["snapshot"][0]
    source = json_rows(snapshot)
    policy = record(next(source)["row"])
    decoder = Decoder(sequence(policy["vocab"]))
    excluded = {key for name in sequence(policy["excluded"]) for key in aliases(string(name))}
    suite = {key for name in sequence(policy["suite"]) for key in aliases(string(name))}
    counts: Counter[str] = Counter()
    index = Index()
    reverse = Index()
    imports = Index()

    def label(role: str) -> str:
        counts[role] += 1
        return f"{role}/{counts[role]}"

    known_dev: set[str] = set()
    dev_admissions: set[str] = set()
    for entry in source:
        role = string(entry["role"])
        row = record(entry["row"])
        tag = label(role)
        if role.startswith("prior-") or role == "review":
            continue
        if role == "dev":
            known_dev.add(canonical_identity(row))
        index.add(tag, row)
        if role.startswith("suite-") and role != "suite-text":
            reverse.add(tag, row)
    findings: list[Record] = []
    for kind, row in bench_rows(files):
        tag = label(kind)
        if canonical_identity(row) not in known_dev and identity_hits(row, excluded, suite):
            findings.append(
                dict(train="reserved/0", benchmark=kind, rows=[counts[kind]], reasons=["identity"])
            )
        if "token_sha256" in row:
            dev_admissions.add(dev_key(row, string(row["token_sha256"])))
        index.add(tag, row)
        reverse.add(tag, row)
        imports.add(tag, row)

    def note(tag: str, hits: dict[str, set[str]]) -> None:
        groups: dict[tuple[str, tuple[str, ...]], list[int]] = defaultdict(list)
        for other, reasons in hits.items():
            kind, _, position = other.partition("/")
            groups[kind, tuple(sorted(reasons))].append(int(position or 0))
        for (kind, why), positions in sorted(groups.items()):
            findings.append(
                dict(train=tag, benchmark=kind, rows=sorted(positions), reasons=list(why))
            )

    screens: dict[str, str] = {}
    admissions: set[str] = set()
    dependencies: set[Path] = set()
    for bank in files["banks"]:
        if not bank.stat().st_size:
            raise ValueError("empty TRAIN bank")
        for row in json_rows(bank):
            screen = record(row["screen"])
            purpose = string(screen["purpose"])
            key = canonical_identity(row)
            if (
                row["role"] != "train"
                or row["ancestry"] != "verified"
                or purpose not in {"fit", "calibration"}
                or screen["target_sha256"] != TARGET
                or screen["bank_sha256"]
                != canonical_identity({k: v for k, v in row.items() if k != "screen"})
                or key in screens
            ):
                raise ValueError("invalid screening bank or duplicate view")
            screens[key] = canonical_identity(screen)
            note(label(purpose), index.matches(row) | identity_hits(row, excluded, suite))
    for path in files["streams"]:
        shard = read_json(path)
        rows = [record(v) for v in sequence(shard["records"])]
        specification = path.parent.parent / "specification.json"
        dependencies.update((specification, path.with_suffix(".receipt")))
        writer = read_json(specification)
        verified_shard(path, shard_binding(writer, [string(r["id"]) for r in rows]))
        if not rows or shard["target_sha256"] != TARGET or shard["skipped"]:
            raise ValueError("incomplete or wrong writer")
        for row in rows:
            view = stream_view(row, decoder)
            source_row = record(row["source_row"])
            screen_id = canonical_identity(row["screen"])
            stream = record(row["stream"])
            if (
                screens.get(string(source_row["bank_row_sha256"])) != screen_id
                or source_row["screen_sha256"] != screen_id
                or record(row["screen"])["provenance_sha256"]
                != canonical_identity(record(shard["provenance"])[string(row["id"])])
                or stream["target_sha256"] != TARGET
            ):
                raise ValueError("writer outside screened banks")
            admissions.add(canonical_identity([screen_id, stream["tokens_sha256"]]))
            note(label("generated"), index.matches(view) | identity_hits(view, excluded, suite))
    del index
    previous: Counter[str] = Counter()
    for entry in json_rows(snapshot):
        role = string(entry["role"])
        if role not in {"prior-stream", "prior-bank", "review"}:
            continue
        row = record(entry["row"])
        previous[role] += 1
        tag = f"{role}/{previous[role]}"
        if role == "review":
            if imports.docs:
                note(tag, imports.matches(row))
        else:
            view = stream_view(row, decoder) if role == "prior-stream" else row
            note(tag, reverse.matches(view))
    inputs(spec)
    if binding != canonical_identity([POLICY, read_json(spec)]):
        raise ValueError("isolation inputs changed")

    def affected(key: str) -> dict[str, int]:
        matches: dict[str, set[object]] = defaultdict(set)
        for item in findings:
            tag = string(item[key])
            if key == "train":
                matches[tag.split("/")[0]].add(tag)
            else:
                matches[tag].update(sequence(item["rows"]))
        return {k: len(v) for k, v in matches.items()}

    report: Record = dict(
        schema=POLICY,
        binding=binding,
        coverage=dict(counts),
        findings=findings,
        history_complete=False,
        counts_are_views=True,
        identity_counts=dict(
            split=len(sequence(policy["excluded"])), suite=len(sequence(policy["suite"]))
        ),
        generated_admissions=len(admissions),
        flagged_training=affected("train"),
        flagged_benchmarks=affected("benchmark"),
        pairs=sum(len(sequence(f["rows"])) for f in findings),
        hard_groups=[n for n, f in enumerate(findings, 1) if "identity" in sequence(f["reasons"])],
    )
    output.mkdir(parents=True, exist_ok=False)
    report_path = write_json(output / "report.json", report)
    digest = sha256_file(report_path)
    quarantined = {
        string(item["benchmark"])
        for item in findings
        if string(item["benchmark"]).startswith("suite-")
        and string(item["benchmark"]) != "suite-text"
    }

    if review is not None:
        quarantined.clear()
        decisions = read_json(review)
        string(decisions["reviewer"])
        cleared = record(decisions["false_positives"])
        if decisions["report_sha256"] != digest or decisions["semantic_review"] != "clear":
            raise ValueError("stale or incomplete semantic review")
        for i, item in enumerate(findings, 1):
            if str(i) in cleared:
                string(cleared.pop(str(i)))
                if "identity" in sequence(item["reasons"]):
                    raise ValueError("hard identity collision")
            elif string(item["train"]).startswith("prior-") and string(
                item["benchmark"]
            ).startswith("suite-"):
                quarantined.add(string(item["benchmark"]))
            else:
                raise ValueError("unresolved isolation finding")
        if cleared:
            raise ValueError("unknown review decision")
    if activate:
        if review is None:
            raise ValueError("independent semantic review required")
        inventory = inventory_hashes(read_json(spec))
        receipt = write_json(
            output / "receipt.json",
            dict(
                schema=POLICY,
                spec=file_ref(spec, output),
                report=file_ref(report_path, output),
                review=file_ref(review, output),
                quarantined=sorted(quarantined),
                admissions=sorted(admissions),
                dev=sorted(dev_admissions),
                dependencies=[file_ref(path, output) for path in sorted(dependencies)],
            ),
        )
        CURRENT.parent.mkdir(exist_ok=True, parents=True)
        with CURRENT.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if CURRENT.exists():
                previous_inventory = record(read_json(CURRENT)["inventory"])
                for name in GROUPS:
                    if not set(sequence(previous_inventory[name])) <= set(inventory[name]):
                        raise ValueError("cannot drop an active isolation input")
            write_json(
                CURRENT, dict(receipt=file_ref(receipt, CURRENT.parent), inventory=inventory)
            )
    return dict(
        coverage=dict(counts),
        pairs=report["pairs"],
        groups=len(findings),
        hard=len(sequence(report["hard_groups"])),
        quarantined_stages=sorted(quarantined),
        report=digest,
        status="active" if activate else "reviewed" if review else "quarantined",
    )


def inventory_hashes(raw: Record) -> dict[str, list[str]]:
    return {name: [string(record(v)["sha256"]) for v in sequence(raw[name])] for name in GROUPS}


def dev_key(row: Record, prompt: str) -> str:
    return canonical_identity([row["id"], row["group"], row["source"], prompt])


class ReviewReceipt:
    def __init__(self, current: Record) -> None:
        self.binding = current
        receipt_path = pinned(current["receipt"], CURRENT.parent)
        receipt = read_json(receipt_path)
        root = receipt_path.parent
        spec = pinned(receipt["spec"], root)
        inputs(spec)
        raw = read_json(spec)
        self.inventory = inventory_hashes(raw)
        for dependency in sequence(receipt["dependencies"]):
            pinned(dependency, root)
        review = read_json(pinned(receipt["review"], root))
        report = read_json(pinned(receipt["report"], root))
        if (
            receipt["schema"] != POLICY
            or current["inventory"] != self.inventory
            or report["binding"] != canonical_identity([POLICY, raw])
            or review["report_sha256"] != record(receipt["report"])["sha256"]
        ):
            raise ValueError("stale isolation receipt")
        self.digest = string(record(current["receipt"])["sha256"])
        self.admissions = set(sequence(receipt["admissions"]))
        self.dev = set(sequence(receipt["dev"]))
        self.quarantined = set(sequence(receipt["quarantined"]))

    def suite(self, stage: str) -> str:
        part = "public" if stage == "repeat" else stage
        if "suite-" + part in self.quarantined:
            raise ValueError("quarantined suite stage: " + part)
        return self.digest

    def require(self, group: str, digest: str) -> None:
        if digest not in self.inventory[group]:
            raise ValueError("unregistered 1.3 isolation input: " + group)


class Clearance(ReviewReceipt):
    def __init__(self) -> None:
        if not CURRENT.is_file():
            raise ValueError("missing active 1.3 isolation audit")
        super().__init__(read_json(CURRENT))

    def stream(self, screen: object, tokens: object) -> None:
        if (
            canonical_identity([screen, canonical_identity({"tokens": tokens})])
            not in self.admissions
        ):
            raise ValueError("unaudited 1.3 answer or screen")

    def capture(self, meta: Record, root: Path) -> None:
        if meta.get("target_sha256") != TARGET:
            raise ValueError("missing or incorrect isolation teacher")
        self.stream(meta.get("screen_sha256"), meta["input_tokens"])
        replay = record(meta["token_replay"])
        source = record(replay["source_metadata"])
        pinned(source, root)
        if replay["tokens_sha256"] != canonical_identity({"tokens": meta["input_tokens"]}):
            raise ValueError("replay tokens differ from isolation inventory")
        original = read_json(pinned(meta["raw_capture"], root))
        for key in (
            "prompt_tokens",
            "input_tokens",
            "logit_positions",
            "greedy_ids",
            "eog_ids",
            "supervised_spans",
        ):
            if meta.get(key) != original.get(key):
                raise ValueError("supervision differs from audited replay")


SELECTION = {
    "exclusions": {
        "dc75941ff84b1ec5974e19e5d6d8e6c8a5461a2e5f1af1d47591162e6e7d51bd",
        "ec9eeedb2bdd246f850d409b50c480db85cb9c425c3d73c1c8f65a0c5bfac646",
    },
    "gate": {
        *TEXTS.values(),
        "22702b8a967bff26605239e9e5df4ad74c2a777154b647294438f7b9250b3cd2",
    },
}


def selection_inputs(raw: Record, root: Path) -> None:
    for key, required in SELECTION.items():
        if not required <= {sha256_file(pinned(v, root)) for v in sequence(raw[key])}:
            raise ValueError("missing 1.3 selection " + key)
