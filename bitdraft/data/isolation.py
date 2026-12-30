import fcntl
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from bitdraft.config import project_root
from bitdraft.data.overlap import Index, aliases, identities, passages
from bitdraft.data.protection import (
    canonical_identity,
    has_heldout_identity,
    has_heldout_record_identity,
    protected_names,
    source_names,
)
from bitdraft.data.streams import check_shard_provenance, provenance, shard_binding, verified_shard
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
DEV_TEMPLATE = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
SNAPSHOT = "ac0075b9a8d571b9de30cc7a146960de20459e7264a044b92c3a83e02705452f"
POLICY = "isolation-1.3-v1"
POLICY_V2 = "isolation-1.3-v2"
POLICIES = frozenset({POLICY, POLICY_V2})
GATE_LINKS_SCHEMA = "isolation-gate-links-v1"
GATE_ARCHIVE = {
    "long-input": "6395641e4d903e0ce153fd4bf6cbc619ccaa22e270dfb7bb0558d44bd0887bac",
}
PUBLIC_LONG_RECORDS = "8279a2317dc5ac35eca14d760a145bfd89f957fe23f1136764b42b7b2208c972"
LINKED_IMPORT_KEYS = frozenset(
    {
        "ancestry",
        "category",
        "group",
        "id",
        "messages",
        "output_cap",
        "role",
        "scenario",
        "thinking",
        "tools",
    }
)
GATE_LINK_KEYS = frozenset(
    {
        "workload_sha256",
        "import_id",
        "import_group",
        "import_role",
        "import_scenario",
        "import_token_sha256",
        "import_record_sha256",
        "gate_workload",
        "gate_workload_sha256",
        "gate_id",
        "gate_group",
        "gate_role",
        "gate_scenario",
        "gate_source",
        "gate_source_key",
        "gate_role_origin",
        "gate_prior_use",
        "gate_record_sha256",
        "content_sha256",
    }
)
_HEX64 = re.compile(r"[0-9a-f]{64}")
CURRENT = project_root() / "artifacts/isolation13/current.json"
TEXTS = {
    "update-gate/frozen/gate-texts.jsonl": "41452242dc15f4bd007206da910fa620945e4b74c1e87c4f4904a0675f5b7083",
    "overnight-1226/protection/text.jsonl": "1bbd79fb1562e8c24040356b523bd55f78e1688b59fed8b18503be22dd0d8de3",
    "overnight-1226/frozen-original/text.jsonl": "b866c21588c61efe87ad7c83d4a7e500863b5a7b55e9fca4a8374135969566b2",
    "overnight-1226/bank1/extra.jsonl": "5801db2c2ea1ba9cff21b7e1c18310dfbc106476ddd4b724218f07f0e852a305",
}
GROUPS = ("banks", "dev", "workloads", "streams")


def _hex64(value: object, message: str) -> str:
    text = string(value)
    if not _HEX64.fullmatch(text):
        raise ValueError(message)
    return text


@lru_cache(maxsize=65536)
def _digest(path: Path, inode: int, modified: int, changed: int, size: int) -> str:
    return sha256_file(path)


def pinned(value: object, root: Path) -> Path:
    pin = record(value)
    _hex64(pin.get("sha256"), "missing isolation pin")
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
    schema = raw.get("schema")
    if schema == POLICY:
        expected = {"schema", "snapshot", *GROUPS}
    elif schema == POLICY_V2:
        expected = {"schema", "snapshot", "gate_links", *GROUPS}
    else:
        raise ValueError("invalid isolation specification")
    if set(raw) != expected:
        raise ValueError("invalid isolation specification")
    path = pinned(raw["snapshot"], spec.parent)
    if record(raw["snapshot"])["sha256"] != SNAPSHOT:
        raise ValueError("wrong isolation snapshot")
    files = {name: [pinned(v, spec.parent) for v in sequence(raw[name])] for name in GROUPS}
    if not files["banks"]:
        raise ValueError("empty training inventory")
    result = files | {"snapshot": [path]}
    if schema == POLICY_V2:
        result["gate_links"] = [pinned(raw["gate_links"], spec.parent)]
    return result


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


def _bench_entries(files: dict[str, list[Path]]) -> Iterator[tuple[str | None, str, Record]]:
    for path in files["workloads"]:
        workload_sha = sha256_file(path)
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
            _hex64(ancestry.get("token_sha256"), "benchmark token pin required")
            string(ancestry["source_key"])
            string(ancestry["source"])
            yield workload_sha, "import-" + role, row
    for path in files["dev"]:
        if not path.stat().st_size:
            raise ValueError("empty DEV bank")
        for row in json_rows(path):
            if row["role"] != "dev":
                raise ValueError("expected DEV only")
            yield None, "import-dev", row


def bench_rows(files: dict[str, list[Path]]) -> Iterator[tuple[str, Record]]:
    for _, kind, row in _bench_entries(files):
        yield kind, row


def identity_keys(row: Record) -> set[str]:
    keys = identities(row)
    for text in passages(row):
        for variant in (text, " ".join(text.split())):
            keys.update([sha256_bytes(variant.encode()), canonical_identity({"text": variant})])
    return keys


def identity_hits(row: Record, excluded: set[str], suite: set[str]) -> dict[str, set[str]]:
    keys = identity_keys(row)
    result = {}
    if keys & excluded or has_heldout_identity(keys) or has_heldout_record_identity(row):
        result["protected-ids"] = {"identity"}
    if keys & suite:
        result["suite-ids"] = {"identity"}
    return result


def _dev_task(row: Record, cap: int) -> Record:
    ancestry = {
        key: row[key]
        for key in ("source", "source_key", "aliases", "token_sha256", "branch", "template_sha256")
        if key in row
    }
    ancestry.update(bank_row=canonical_identity(row), subtype=row.get("subtype", "default"))
    return {
        "id": row["id"],
        "group": row.get("split", row["group"]),
        "role": "dev",
        "category": row["category"],
        "scenario": "agentic" if row["category"] == "agentic" else "general",
        "messages": row["messages"],
        "tools": row.get("tools", []),
        "thinking": row["thinking"],
        "output_cap": cap,
        "ancestry": ancestry,
    }


def _dev_bindings(
    paths: list[Path],
    frozen: dict[str, Record],
    excluded: set[str],
    suite: set[str],
    suite_contents: set[str],
) -> tuple[dict[str, str], dict[Path, str]]:
    bindings: dict[str, str] = {}
    ledgers: dict[Path, set[str]] = {}
    pins: dict[Path, str] = {}
    for path in paths:
        for row in json_rows(path):
            original = frozen.get(string(row["id"]))
            if original is None or row.get("template_sha256") != DEV_TEMPLATE:
                continue
            if "protection" not in row or original.get("role") != "dev":
                continue
            expected = original | dict(template_sha256=DEV_TEMPLATE, protection=row["protection"])
            if canonical_identity(row) != canonical_identity(expected):
                continue
            ledger = pinned(row["protection"], path.parent)
            if ledger not in ledgers:
                pins[ledger] = string(record(row["protection"])["sha256"])
                ledgers[ledger] = protected_names(ledger)
            required = source_names(row) | {"heldout24", string(row["token_sha256"])}
            if not required <= ledgers[ledger]:
                raise ValueError("incomplete rebound DEV protection")
            for view in (
                row,
                _dev_task(row, 128),
                _dev_task(row, 512),
                _dev_task(row, 1024),
                _dev_task(row, 1536),
            ):
                if not linked_identity_hits(view, original, excluded, suite, suite_contents):
                    bindings[canonical_identity(view)] = canonical_identity(original)
    return bindings, pins


def _expected_long_category(gate_row: Record) -> str:
    group = string(gate_row.get("group"))
    match = re.fullmatch(r"speed-throughput:throughput_(8k|16k):[0-9a-f]+", group)
    if match is None:
        raise ValueError("invalid frozen long gate identity")
    return f"{match[1]}-{string(gate_row.get('category'))}"


def verify_gate_link(link: Record, workload_sha256: str, row: Record, gate_row: Record) -> None:
    if set(link) != GATE_LINK_KEYS:
        raise ValueError("invalid frozen gate link fields")
    gate_workload = string(link["gate_workload"])
    if (
        gate_workload not in GATE_ARCHIVE
        or string(link["gate_workload_sha256"]) != GATE_ARCHIVE[gate_workload]
    ):
        raise ValueError("unregistered frozen gate workload")
    if string(link["workload_sha256"]) != workload_sha256:
        raise ValueError("gate link workload mismatch")
    gate_id = string(gate_row.get("id"))
    gate_group = string(gate_row.get("group"))
    gate_role = string(gate_row.get("role"))
    gate_scenario = string(gate_row.get("scenario"))
    gate_ancestry = record(gate_row.get("ancestry"))
    gate_source = string(gate_ancestry.get("source"))
    gate_source_key = string(gate_ancestry.get("source_key"))
    gate_role_origin = string(gate_ancestry.get("role_origin"))
    gate_prior_use = string(gate_ancestry.get("prior_use"))
    gate_tools = sequence(gate_row.get("tools", []))
    if (
        not gate_id.startswith("gate-")
        or gate_role != "confirmation"
        or gate_scenario != "long-input"
        or gate_source != "speed-bench-throughput"
        or gate_role_origin != "release-gate-v1"
        or gate_prior_use != "public-benchmark"
        or gate_group != gate_source_key
        or gate_tools
        or gate_row.get("thinking") is not False
        or gate_row.get("output_cap") != 512
    ):
        raise ValueError("frozen gate record is not an eligible long-input confirmation task")
    expected_category = _expected_long_category(gate_row)
    if not set(row) <= LINKED_IMPORT_KEYS:
        raise ValueError("unexpected field on gate-linked import")
    import_role = string(row.get("role"))
    if import_role != "public":
        raise ValueError("frozen gate link requires public evaluation-only role")
    import_scenario = string(row.get("scenario"))
    if import_scenario != "long":
        raise ValueError("frozen gate link requires long scenario")
    if row.get("category") != expected_category:
        raise ValueError("gate-linked import category mismatch")
    row_ancestry = record(row.get("ancestry"))
    token_sha = _hex64(row_ancestry.get("token_sha256"), "missing import token pin")
    if (
        set(row_ancestry) != set(gate_ancestry) | {"token_sha256"}
        or {k: v for k, v in row_ancestry.items() if k != "token_sha256"} != gate_ancestry
    ):
        raise ValueError("gate-linked import ancestry mismatch")
    if string(row.get("id")) != gate_group:
        raise ValueError("gate-linked import identity mismatch")
    if row["messages"] != gate_row["messages"]:
        raise ValueError("gate-linked import messages mismatch")
    if sequence(row.get("tools", [])) != gate_tools:
        raise ValueError("gate-linked import tools mismatch")
    if row.get("thinking") != gate_row.get("thinking") or row.get("output_cap") != gate_row.get(
        "output_cap"
    ):
        raise ValueError("gate-linked import policy mismatch")
    content_sha = canonical_identity([gate_row["messages"], gate_tools])
    expected: Record = dict(
        workload_sha256=workload_sha256,
        import_id=string(row["id"]),
        import_group=string(row["group"]),
        import_role=import_role,
        import_scenario=import_scenario,
        import_token_sha256=token_sha,
        import_record_sha256=canonical_identity(row),
        gate_workload=gate_workload,
        gate_workload_sha256=GATE_ARCHIVE[gate_workload],
        gate_id=gate_id,
        gate_group=gate_group,
        gate_role=gate_role,
        gate_scenario=gate_scenario,
        gate_source=gate_source,
        gate_source_key=gate_source_key,
        gate_role_origin=gate_role_origin,
        gate_prior_use=gate_prior_use,
        gate_record_sha256=canonical_identity(gate_row),
        content_sha256=content_sha,
    )
    if link != expected:
        raise ValueError("frozen gate link proof mismatch")


def gate_link_entry(
    workload_sha256: str,
    row: Record,
    gate_row: Record,
    gate_workload: str = "long-input",
) -> Record:
    if gate_workload not in GATE_ARCHIVE:
        raise ValueError("unregistered frozen gate workload")
    gate_ancestry = record(gate_row.get("ancestry"))
    row_ancestry = record(row.get("ancestry"))
    gate_tools = sequence(gate_row.get("tools", []))
    link: Record = dict(
        workload_sha256=_hex64(workload_sha256, "invalid workload pin"),
        import_id=string(row.get("id")),
        import_group=string(row.get("group")),
        import_role=string(row.get("role")),
        import_scenario=string(row.get("scenario")),
        import_token_sha256=_hex64(row_ancestry.get("token_sha256"), "missing import token pin"),
        import_record_sha256=canonical_identity(row),
        gate_workload=gate_workload,
        gate_workload_sha256=GATE_ARCHIVE[gate_workload],
        gate_id=string(gate_row.get("id")),
        gate_group=string(gate_row.get("group")),
        gate_role=string(gate_row.get("role")),
        gate_scenario=string(gate_row.get("scenario")),
        gate_source=string(gate_ancestry.get("source")),
        gate_source_key=string(gate_ancestry.get("source_key")),
        gate_role_origin=string(gate_ancestry.get("role_origin")),
        gate_prior_use=string(gate_ancestry.get("prior_use")),
        gate_record_sha256=canonical_identity(gate_row),
        content_sha256=canonical_identity([gate_row["messages"], gate_tools]),
    )
    verify_gate_link(link, workload_sha256, row, gate_row)
    return link


def load_gate_links(
    path: Path,
    workload_hashes: set[str],
    known_gate: dict[str, tuple[int, Record]],
) -> tuple[dict[tuple[str, str], tuple[Record, int, Record]], dict[tuple[str, str], Record]]:
    raw = read_json(path)
    if (
        set(raw) != {"schema", "snapshot", "links"}
        or raw["schema"] != GATE_LINKS_SCHEMA
        or raw["snapshot"] != SNAPSHOT
    ):
        raise ValueError("invalid frozen gate links manifest")
    items = sequence(raw["links"])
    if not items:
        raise ValueError("empty frozen gate links manifest")
    by_id: dict[tuple[str, str], tuple[Record, int, Record]] = {}
    by_record: dict[tuple[str, str], Record] = {}
    seen_gate_records: set[tuple[str, str]] = set()
    seen_gate_ids: set[tuple[str, str]] = set()
    for item in items:
        link = record(item)
        if set(link) != GATE_LINK_KEYS:
            raise ValueError("invalid frozen gate link fields")
        wl_sha = _hex64(link["workload_sha256"], "invalid workload pin")
        if wl_sha not in workload_hashes:
            raise ValueError("gate link references unregistered workload")
        _hex64(link["import_token_sha256"], "invalid import token pin")
        rec_sha = _hex64(link["import_record_sha256"], "invalid import record pin")
        _hex64(link["gate_workload_sha256"], "invalid gate workload pin")
        gate_sha = _hex64(link["gate_record_sha256"], "invalid gate record pin")
        _hex64(link["content_sha256"], "invalid content pin")
        if gate_sha not in known_gate:
            raise ValueError("unknown frozen gate record")
        gate_ordinal, gate_row = known_gate[gate_sha]
        id_key = (wl_sha, string(link["import_id"]))
        rec_key = (wl_sha, rec_sha)
        gate_rec_key = (wl_sha, gate_sha)
        gate_id_key = (wl_sha, string(link["gate_id"]))
        if (
            id_key in by_id
            or rec_key in by_record
            or gate_rec_key in seen_gate_records
            or gate_id_key in seen_gate_ids
        ):
            raise ValueError("duplicate frozen gate link")
        by_id[id_key] = (link, gate_ordinal, gate_row)
        by_record[rec_key] = link
        seen_gate_records.add(gate_rec_key)
        seen_gate_ids.add(gate_id_key)
    return by_id, by_record


def linked_identity_hits(
    row: Record,
    gate_row: Record,
    excluded: set[str],
    suite: set[str],
    suite_contents: set[str],
) -> dict[str, set[str]]:
    row_keys = identity_keys(row)
    gate_keys = identity_keys(gate_row)
    result: dict[str, set[str]] = {}
    if (
        (row_keys & excluded) - gate_keys
        or has_heldout_identity(row_keys | gate_keys)
        or has_heldout_record_identity(row)
        or has_heldout_record_identity(gate_row)
    ):
        result["protected-ids"] = {"identity"}
    content_sha = canonical_identity([gate_row["messages"], sequence(gate_row.get("tools", []))])
    if ((row_keys | gate_keys) & suite) or content_sha in suite_contents:
        result["suite-ids"] = {"identity"}
    return result


def audit(spec: Path, output: Path, review: Path | None = None, activate: bool = False) -> Record:
    files = inputs(spec)
    raw_spec = read_json(spec)
    schema = string(raw_spec["schema"])
    binding = canonical_identity([schema, raw_spec])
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
    frozen_dev: dict[str, Record] = {}
    known_gate: dict[str, tuple[int, Record]] = {}
    suite_contents: set[str] = set()
    dev_admissions: set[str] = set()
    for entry in source:
        role = string(entry["role"])
        row = record(entry["row"])
        tag = label(role)
        if role.startswith("prior-") or role == "review":
            continue
        if role == "dev" and not has_heldout_record_identity(row):
            known_dev.add(canonical_identity(row))
            frozen_dev[string(row["id"])] = row
        if role == "gate":
            gate_sha = canonical_identity(row)
            if gate_sha in known_gate:
                raise ValueError("duplicate frozen gate record")
            known_gate[gate_sha] = (counts[role], row)
        index.add(tag, row)
        if role.startswith("suite-") and role != "suite-text":
            reverse.add(tag, row)
            if "messages" in row:
                suite_contents.add(
                    canonical_identity([row["messages"], sequence(row.get("tools", []))])
                )
    gate_links_by_id: dict[tuple[str, str], tuple[Record, int, Record]] = {}
    gate_links_by_record: dict[tuple[str, str], Record] = {}
    links_path: Path | None = None
    links_sha256: str | None = None
    dev_bindings: dict[str, str] = {}
    dev_pins: dict[Path, str] = {}
    if schema == POLICY_V2:
        dev_bindings, dev_pins = _dev_bindings(
            files["dev"], frozen_dev, excluded, suite, suite_contents
        )
        links_path = files["gate_links"][0]
        links_sha256 = string(record(raw_spec["gate_links"])["sha256"])
        workload_hashes = {string(record(v)["sha256"]) for v in sequence(raw_spec["workloads"])}
        gate_links_by_id, gate_links_by_record = load_gate_links(
            links_path, workload_hashes, known_gate
        )
    findings: list[Record] = []
    verified_links: list[Record] = []
    dev_links: dict[str, str] = {}
    used_links: set[tuple[str, str]] = set()
    for workload_sha, kind, row in _bench_entries(files):
        tag = label(kind)
        row_sha = canonical_identity(row)
        linked = False
        if schema == POLICY_V2 and workload_sha is not None:
            id_key = (workload_sha, string(row["id"]))
            rec_key = (workload_sha, row_sha)
            entry_by_id = gate_links_by_id.get(id_key)
            entry_by_rec = gate_links_by_record.get(rec_key)
            if entry_by_id is not None or entry_by_rec is not None:
                if entry_by_id is None:
                    raise ValueError("frozen gate link identity mismatch")
                link, gate_ordinal, gate_row = entry_by_id
                if id_key in used_links:
                    raise ValueError("duplicate gate-linked import row")
                verify_gate_link(link, workload_sha, row, gate_row)
                used_links.add(id_key)
                linked = True
                residual = linked_identity_hits(row, gate_row, excluded, suite, suite_contents)
                if residual:
                    findings.append(
                        dict(
                            train="reserved/0",
                            benchmark=kind,
                            rows=[counts[kind]],
                            reasons=["identity"],
                        )
                    )
                verified_links.append(
                    dict(
                        benchmark=kind,
                        row=counts[kind],
                        gate_row=gate_ordinal,
                        workload_sha256=workload_sha,
                        import_id=string(link["import_id"]),
                        import_role=string(link["import_role"]),
                        import_scenario=string(link["import_scenario"]),
                        import_record_sha256=string(link["import_record_sha256"]),
                        import_token_sha256=string(link["import_token_sha256"]),
                        gate_workload=string(link["gate_workload"]),
                        gate_workload_sha256=string(link["gate_workload_sha256"]),
                        gate_id=string(link["gate_id"]),
                        gate_role=string(link["gate_role"]),
                        gate_scenario=string(link["gate_scenario"]),
                        gate_source=string(link["gate_source"]),
                        gate_role_origin=string(link["gate_role_origin"]),
                        gate_prior_use=string(link["gate_prior_use"]),
                        gate_record_sha256=string(link["gate_record_sha256"]),
                        content_sha256=string(link["content_sha256"]),
                        link_sha256=canonical_identity(link),
                        residual_identity_hit=bool(residual),
                    )
                )
        if kind == "import-dev" and row_sha in dev_bindings:
            dev_links[tag] = dev_bindings[row_sha]
        elif not linked and (
            (row_sha not in known_dev and identity_hits(row, excluded, suite))
            or (
                schema == POLICY_V2
                and row_sha in known_dev
                and linked_identity_hits(row, row, excluded, suite, suite_contents)
            )
        ):
            findings.append(
                dict(train="reserved/0", benchmark=kind, rows=[counts[kind]], reasons=["identity"])
            )
        if "token_sha256" in row:
            dev_admissions.add(dev_key(row, string(row["token_sha256"])))
        index.add(tag, row)
        reverse.add(tag, row)
        imports.add(tag, row)
    if schema == POLICY_V2 and len(used_links) != len(gate_links_by_id):
        raise ValueError("unused frozen gate link")

    linked_panels: dict[str, list[str]] = defaultdict(list)
    for item in verified_links:
        linked_panels[string(item["workload_sha256"])].append(string(item["import_record_sha256"]))
    for hashes in linked_panels.values():
        if canonical_identity(sorted(hashes)) != PUBLIC_LONG_RECORDS:
            raise ValueError("unrecognized public long-input panel")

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
    dependencies = set(dev_pins)
    if links_path is not None:
        dependencies.add(links_path)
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
                or screen["provenance_sha256"] != canonical_identity(provenance(row))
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
        check_shard_provenance(shard, rows)
        for row in rows:
            view = stream_view(row, decoder)
            source_row = record(row["source_row"])
            screen_id = canonical_identity(row["screen"])
            stream = record(row["stream"])
            if (
                screens.get(string(source_row["bank_row_sha256"])) != screen_id
                or source_row["screen_sha256"] != screen_id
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
    if binding != canonical_identity([schema, read_json(spec)]) or any(
        sha256_file(ledger) != digest for ledger, digest in dev_pins.items()
    ):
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
        schema=schema,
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
    if schema == POLICY_V2:
        report["gate_links_sha256"] = links_sha256
        report["linked_gate_tasks"] = len(verified_links)
        report["gate_links"] = verified_links
        if dev_links:
            report["frozen_dev_links"] = dev_links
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
        if schema == POLICY_V2 and (
            decisions.get("gate_links_sha256") != links_sha256
            or decisions.get("gate_links_review") != "clear"
        ):
            raise ValueError("stale or incomplete gate links review")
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
        link_digests = sorted(string(item["link_sha256"]) for item in verified_links)
        receipt_body: Record = dict(
            schema=schema,
            spec=file_ref(spec, output),
            report=file_ref(report_path, output),
            review=file_ref(review, output),
            quarantined=sorted(quarantined),
            admissions=sorted(admissions),
            dev=sorted(dev_admissions),
            dependencies=[file_ref(path, output) for path in sorted(dependencies)],
        )
        if schema == POLICY_V2 and links_path is not None:
            receipt_body["gate_links"] = file_ref(links_path, output)
            receipt_body["gate_links_digests"] = link_digests
        receipt = write_json(output / "receipt.json", receipt_body)
        CURRENT.parent.mkdir(exist_ok=True, parents=True)
        with CURRENT.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if CURRENT.exists():
                previous_current = read_json(CURRENT)
                previous_inventory = record(previous_current["inventory"])
                for name in GROUPS:
                    if not set(sequence(previous_inventory[name])) <= set(inventory[name]):
                        raise ValueError("cannot drop an active isolation input")
                previous_links = set(sequence(previous_current.get("gate_links", [])))
                if not previous_links <= set(link_digests):
                    raise ValueError("cannot drop an active gate link")
            current_body: Record = dict(
                receipt=file_ref(receipt, CURRENT.parent), inventory=inventory
            )
            if schema == POLICY_V2:
                current_body["gate_links"] = link_digests
            write_json(CURRENT, current_body)
    summary: Record = dict(
        coverage=dict(counts),
        pairs=report["pairs"],
        groups=len(findings),
        hard=len(sequence(report["hard_groups"])),
        quarantined_stages=sorted(quarantined),
        report=digest,
        status="active" if activate else "reviewed" if review else "quarantined",
    )
    if schema == POLICY_V2:
        summary["linked_gate_tasks"] = len(verified_links)
        summary["gate_links"] = links_sha256
    return summary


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
        schema = string(raw["schema"])
        self.inventory = inventory_hashes(raw)
        for dependency in sequence(receipt["dependencies"]):
            pinned(dependency, root)
        review = read_json(pinned(receipt["review"], root))
        report = read_json(pinned(receipt["report"], root))
        if (
            schema not in POLICIES
            or receipt["schema"] != schema
            or current["inventory"] != self.inventory
            or report["binding"] != canonical_identity([schema, raw])
            or review["report_sha256"] != record(receipt["report"])["sha256"]
        ):
            raise ValueError("stale isolation receipt")
        if schema == POLICY_V2:
            links_ref = record(receipt["gate_links"])
            pinned(links_ref, root)
            links_sha = string(record(raw["gate_links"])["sha256"])
            if (
                links_ref["sha256"] != links_sha
                or review.get("gate_links_sha256") != links_sha
                or review.get("gate_links_review") != "clear"
                or report.get("gate_links_sha256") != links_sha
                or current.get("gate_links") != receipt.get("gate_links_digests")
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
