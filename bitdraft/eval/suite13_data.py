import re
import zlib
from collections import Counter
from itertools import islice
from pathlib import Path

from bitdraft.data.bank import comparison_texts, text_fingerprints
from bitdraft.data.protection import (
    ProtectedCode,
    canonical_identity,
    has_heldout_record_identity,
    sensitive_text,
    source_names,
    tool_families,
)
from bitdraft.data.sources import swe_rebench
from bitdraft.data.tokenizer import TemplateRefused, Tokenizer, json_rows, parquet_rows
from bitdraft.eval.gate import THINKING_CATEGORIES, _object_types
from bitdraft.eval.metrics import json_sha256
from bitdraft.eval.suite13 import (
    MODELS,
    SEED,
    TOKENIZER,
    Row,
    execute,
    pins,
    require,
    validate_session,
    verify_files,
)
from bitdraft.io import canonical_json, read_json, record, sequence, sha256_file, string, write_json

QUAL = "update-gate/inputs/qualitative/resolved.parquet"
TURNS = {
    "code": [3, 5, 10, 15, 18, 26, 34, 58, 66],
    "writing": [80, 94, 99, 103, 108, 127, 132, 142, 563, 590, 634, 639],
    "extraction": [320, 329, 333, 339, 345, 359, 366, 391, 399],
    "reasoning": [402, 405, 407, 409, 411, 412, 419, 420, 430],
    "science": [177, 191, 201, 493, 499, 503, 526, 533, 547],
}
DEV_DIALOGUES = [
    (
        "Write a two-day hiking itinerary for a family in the Lake District.",
        "Adjust it for heavy rain on the first day and keep the second day outdoors.",
    ),
    (
        "Implement a Python function to count words in a file.",
        "Adapt your function to process a stream of files and return the top five words.",
    ),
    (
        "Draft a brief invitation for a community garden opening.",
        "Rewrite it as a 60-word text message with a more informal tone.",
    ),
    (
        "Explain how tides work to a beginning physics student.",
        "Use the same explanation to predict what changes during a new moon.",
    ),
]


def order(value: object) -> str:
    return json_sha256([SEED, value])


def user(text: str) -> Row:
    return dict(role="user", content=text)


def check_source_identity(row: Row) -> None:
    require(not has_heldout_record_identity(row), "protected suite source")


def conversations(root: Path) -> list[Row]:
    data: list[Row] = list(parquet_rows(root / QUAL))
    dialogues = []
    for kind, indices in TURNS.items():
        for j, i in enumerate(sorted(indices, key=lambda x: order(data[x]["question_id"]))):
            row = data[i]
            check_source_identity(row)
            dialogues.append(
                dict(
                    id=row["question_id"],
                    category=kind,
                    part="public" if j % 3 == 0 else "reference",
                    first=row["turns"][0],
                    second=row["turns"][1],
                )
            )
    for i, (first, second) in enumerate(DEV_DIALOGUES):
        dialogues.append(
            dict(id=f"dialogue-{i}", category="authored", part="dev", first=first, second=second)
        )
    require(
        len({r["first"] for r in dialogues}) == len(dialogues)
        and len({r["second"] for r in dialogues}) == len(dialogues),
        "duplicate follow-up",
    )
    return dialogues


def history_answers(
    root: Path, folder: Path, tasks: list[Row], binding: str | None = None
) -> list[Row]:
    rows = validate_session(root, folder, "target", MODELS, tasks, 1, binding)
    for i, row in enumerate(rows, 1):
        response = record(record(sequence(read_json(folder / f"{i}.json")["rows"])[0])["response"])
        row["answer"] = string(response["content"])
    return rows


def histories(root: Path, out: Path, run: bool) -> list[Row]:
    verify_files(
        root,
        [n for n in pins() if n.startswith("stock-") or n in {QUAL, MODELS["target"], TOKENIZER}],
    )
    dialogs = conversations(root)
    with Tokenizer(root / TOKENIZER, root / MODELS["target"], out / "history-render.log") as tok:
        tasks = [
            dict(
                id=r["id"],
                tokens=list(tok.tokenize(tok.render([user(r["first"])], []))),
                scenario="history",
                cap=1024,
                seed=8101,
            )
            for r in dialogs
        ]
    folder = out / "histories"
    if run:
        execute(root, folder, "target", MODELS, tasks, 1)
    rows = history_answers(root, folder, tasks)
    for r, row in zip(dialogs, rows, strict=True):
        r.update(
            messages=[
                user(r.pop("first")),
                dict(role="assistant", content=row["answer"]),
                user(r.pop("second")),
            ],
            history=row["signature"],
        )
    print(
        "histories",
        len(rows),
        "cap hits",
        sum(r["hit"] for r in rows),
        Counter(d["category"] for d in dialogs),
    )
    write_json(out / "history.json", dialogs, indent=None)
    return dialogs


CAPS = {
    "general": 1024,
    "sampled": 1024,
    "thinking": 2048,
    "multi": 512,
    "long": 512,
    "agentic": 512,
    "tools": 256,
    "batch": 256,
}
DEV_CAPS = {
    "general": [256, 512, 1024, 2048],
    "sampled": [256, 512, 1024, 2048],
    "thinking": [512, 1024, 2048, 4096],
    "multi": [256, 512, 1024],
    "agentic": [256, 512, 1024],
    "long": [256, 512, 1024],
    "tools": [128, 256, 512],
}
KINDS = ["simple", "multiple", "parallel", "parallel_multiple", "live_simple", "live_multiple"]


def valid_schema(schema: Row) -> bool:
    kind = schema.get("type")
    if kind == "object":
        props = schema.get("properties", {})
        req = schema.get("required", [])
        return (
            isinstance(props, dict)
            and isinstance(req, list)
            and all(isinstance(n, str) and n in props for n in req)
            and all(isinstance(v, dict) and valid_schema(v) for v in props.values())
        )
    if kind == "array":
        return isinstance(schema.get("items"), dict) and valid_schema(schema["items"])
    return kind in ("number", "integer", "string", "boolean", "null")


def valid_bfcl(tools: list[Row], kind: str) -> bool:
    funcs = [t["function"] for t in tools]
    names = {f["name"] for f in funcs}
    return (
        bool(funcs)
        and (len(funcs) > 1) == ("multiple" in kind)
        and len(names) == len(funcs)
        and all(
            re.fullmatch(r"[\w.-]+", f["name"])
            and f.get("description")
            and f["parameters"].get("type") == "object"
            and valid_schema(f["parameters"])
            for f in funcs
        )
    )


def raw_tools(root: Path, kind: str) -> list[Row]:
    rows = []
    for item in json_rows(root / f"update-gate/inputs/BFCL_v3_{kind}.json"):
        questions = sequence(item["question"])
        tools: list[Row] = [
            dict(type="function", function=record(_object_types(f)))
            for f in sequence(item["function"])
        ]
        messages = [record(m) for m in sequence(questions[0])]
        if (
            len(questions) != 1
            or len(messages) != 1
            or messages[0]["role"] != "user"
            or not valid_bfcl(tools, kind)
        ):
            continue
        check_source_identity(item)
        rows.append(
            dict(
                id="bfcl:" + string(item["id"]),
                category=kind,
                messages=messages,
                tools=tools,
                group=tool_families(tools)[0],
                family="bfcl:" + kind,
                subject=kind,
            )
        )
    return rows


def retained(root: Path) -> tuple[set[str], list[Row]]:
    denied = set()
    ids = set()
    for f in pins():
        if f.startswith("datasets/"):
            for value in sequence(read_json(root / f)["records"]):
                row: Row = record(value)
                ids.add(row["id"])
                denied.update(
                    [row["id"], row["group"], *row["aliases"], row["source_row"]["token_sha256"]]
                )
                if row["source"] == "swe-rebench":
                    denied.add(
                        "repository:"
                        + row["group"].split(":", 1)[1].replace("__", "/").rsplit("-", 1)[0].lower()
                    )
    ranked = set(sequence(read_json(root / "wsp-clean/cache/train_freq_ranking.json")["ids"]))
    require(len(ids) == 2638 and len(ranked) == 987 and ranked <= ids, "unbound ranking bank")
    for kind in ("raw", "fused"):
        require(
            all(
                record(v)["id"] in ranked
                for v in sequence(
                    read_json(root / f"wsp-clean/qualified/{kind}_splits.json")["probe"]
                )
            ),
            "unknown calibration",
        )
    banks: list[Row] = [v for f in pins() if f.endswith(".jsonl") for v in json_rows(root / f)]
    for row in banks:
        denied.update(source_names(row) | text_fingerprints(row) | {row["token_sha256"]})
    denied.update(
        string(v)
        for v in sequence(
            read_json(root / "overnight-1226/frozen-original/identities.json")["identities"]
        )
    )
    require(
        "heldout24"
        in set(
            sequence(read_json(root / "overnight-1226/protection/identities.json")["identities"])
        ),
        "missing protection",
    )
    return denied, banks


def speed_row(r: Row) -> Row:
    check_source_identity(r)
    source = r["source"]
    family = source.split("/")[4] if "huggingface" in source else source.split("/")[3]
    subject = r["sub_category"] or (
        r["src_id"].split("/")[0] if "humanevalpack" in source else family
    )
    return dict(
        id=r["question_id"],
        category=r["category"],
        messages=[user(r["turns"][0])],
        group=order([source, r["src_id"]]),
        family=family,
        subject=subject,
    )


def materialize(r: Row, tok: Tokenizer, scenario: str) -> Row:
    require(not has_heldout_record_identity(r), "protected suite identity")
    messages = r["messages"]
    tools = r.get("tools", [])
    prompt = tok.render(messages, tools, scenario == "thinking")
    tokens = list(tok.tokenize(prompt))
    require(
        bool(tokens) and "FULL BENCHMARK DATA SHOULD BE FETCHED" not in prompt, "empty or masked"
    )
    if tools:
        require(all(t["function"]["name"] in prompt for t in tools), "tool omitted")
    if scenario == "multi":
        require(
            messages[1]["content"].strip() in prompt and messages[2]["content"].strip() in prompt,
            "lost follow-up",
        )
    cap = 1024 if scenario == "history" else CAPS[scenario]
    text = messages[0]["content"] if scenario != "agentic" else prompt
    return dict(
        id=r["id"],
        category=r["category"],
        group=r["group"],
        family=r["family"],
        subject=r["subject"],
        scenario=scenario,
        cap=cap,
        tokens=tokens,
        input=len(tokens),
        seed=8101,
        content=json_sha256([messages, tools]),
        compress=round(len(zlib.compress(text.encode())) / len(text.encode()), 3),
        functions=len(tools),
        format="tools"
        if tools
        else "dialogue"
        if len(messages) > 1
        else "structured"
        if re.search(r"\b(json|yaml|csv|xml|table|markdown)\b", text, re.I)
        else "code"
        if re.search(r"```|def |function |class ", text)
        else "text",
        **({"history": r["history"]} if "history" in r else {}),
    )


def dev_rows(root: Path, tok: Tokenizer, banks: list[Row]) -> list[Row]:
    frozen: Row = read_json(root / "data-followup-1227/frozen.json")
    reserved = {r["id"] for k in ("reserved", "calibration") for r in frozen["rosters"][k]}
    pool = sorted(
        [
            r
            for r in banks
            if r["role"] == "dev"
            and r["id"] not in reserved
            and r["convention"] == "native"
            and not has_heldout_record_identity(r)
        ],
        key=lambda r: order(r["id"]),
    )
    result = []
    used = set()
    for scenario, categories in {
        "general": ["code", "conversation", "documents", "multilingual", "reasoning", "writing"]
        * 2,
        "sampled": ["code", "conversation", "documents", "multilingual", "reasoning", "writing"]
        * 2,
        "thinking": ["code", "reasoning"] * 3,
        "long": ["documents"] * 6,
        "agentic": ["agentic"] * 6,
        "tools": ["tools"] * 6,
    }.items():
        for j, cat in enumerate(categories):
            r = next(
                r
                for r in pool
                if r["category"] == cat
                and r["id"] not in used
                and (
                    r["input_tokens"] >= 6144
                    if scenario in ("long", "agentic")
                    else r["input_tokens"] < 4096
                )
            )
            used.add(r["id"])
            t = materialize(r | dict(family=r["source"], subject=r["subtype"]), tok, scenario)
            result.append(
                t | dict(part="dev", seed=9201 + j % 3 if scenario == "sampled" else 8101)
            )
    return result


class Audit:
    def __init__(self, root: Path, tok: Tokenizer) -> None:
        self.tok = tok
        self.denied, self.banks = retained(root)
        self.protection = set(
            sequence(read_json(root / "overnight-1226/protection/identities.json")["identities"])
        )
        self.groups: set[str] = set()
        self.functions: set[str] = set()
        self.docs: set[str] = set()
        self.counts: Counter[str] = Counter()
        self.exclusions = set(self.denied)
        self.protected = ProtectedCode([])
        self.texts: list[str] = []
        self.tasks: list[Row] = []
        self.sources: dict[str, Row] = {}
        for r in self.banks:
            for text in comparison_texts(r):
                self.protect(text)

    def protect(self, text: str) -> None:
        normalized = " ".join(text.casefold().split())
        key = order(normalized)
        if key not in self.docs:
            self.docs.add(key)
            self.protected.add(normalized)

    def take(self, r: Row, scenario: str, part: str, seed: int = 8101) -> bool:
        reason = f"{scenario}/{r['category']}/"

        def reject(msg: str) -> bool:
            self.counts[reason + msg] += 1
            return False

        names = {r["id"], r["group"], canonical_identity(r["messages"])} | text_fingerprints(r)
        if scenario == "history":
            names.add(r["source_key"])
            names.update(text_fingerprints(dict(messages=[user(r["followup"])])))
        if scenario == "tools":
            names.update(tool_families(r["tools"]))
        if names & self.denied or has_heldout_record_identity(r):
            return reject("protected")
        if r["group"] in self.groups:
            return reject("family")
        if scenario == "tools" and names & self.functions:
            return reject("function")
        if scenario == "tools" and sensitive_text(r):
            return reject("sensitive")
        texts = (
            []
            if scenario == "agentic"
            else [m["content"] for m in r["messages"] if m["role"] == "user"]
        )
        if scenario == "history":
            texts.append(r["followup"])
        normalized = [" ".join(x.casefold().split()) for x in texts]
        if scenario == "history" and len(set(normalized)) != 2:
            return reject("duplicate")
        if any(not s or order(s) in self.docs for s in normalized):
            return reject("duplicate")
        if any(self.protected.matches(s) for s in normalized):
            return reject("near")
        try:
            t = materialize(r, self.tok, scenario)
        except TemplateRefused:
            return reject("render")
        if t["input"] + t["cap"] + 8 >= (4096 if scenario == "batch" else 32768):
            return reject("context")
        if scenario == "agentic" and not 6144 <= t["input"] <= 24576:
            return reject("agent_length")
        token_id = canonical_identity(dict(tokens=t["tokens"]))
        reserved = {r["id"], r["group"]} & self.protection
        if token_id in self.protection or any(
            not key.startswith(("gate-", "repository:", "speed-throughput:", "bfcl:"))
            for key in reserved
        ):
            return reject("legacy_alias")
        names.add(token_id)
        if scenario == "multi" and r["family"] == "wildchat":
            names.add(r["source_key"])
        elif scenario in {"general", "thinking", "multi", "batch", "sampled"}:
            names.add("speed:" + r["id"])
        if scenario == "agentic":
            names.update(
                [
                    r["group"].removeprefix("repository:"),
                    r.get("ancestry", {}).get("source_key", r.get("source_key")),
                ]
            )
        if names & self.denied:
            return reject("protected_tokens")
        self.groups.add(r["group"])
        if scenario == "tools":
            self.functions.update(tool_families(r["tools"]))
        for text in normalized:
            self.docs.add(order(text))
            self.protected.add(text)
        self.texts.extend(texts)
        self.exclusions.update(names)
        self.tasks.append(t | dict(part=part, seed=seed))
        self.sources[t["id"]] = r
        return True

    def fill(self, pool: list[Row], scenario: str, n: int, part: str, category: str) -> None:
        taken = 0
        for r in sorted(pool, key=lambda r: order([scenario, r["id"]])):
            if r["category"] == category and self.take(
                r, scenario, part, 9201 + taken % 3 if scenario == "sampled" else 8101
            ):
                taken += 1
                if taken == n:
                    return
        raise ValueError(f"short {part}/{scenario}/{category}: {taken}/{n} {self.counts}")


def long_pool(root: Path) -> list[Row]:
    long = []
    info = {
        r["question_id"]: r
        for s in (8, 16)
        for r in parquet_rows(
            root / f"update-gate/inputs/throughput_{s}k/resolved.parquet",
            ["question_id", "source", "src_id", "sub_category"],
        )
    }
    for value in sequence(
        read_json(root / "update-gate/frozen/workloads/long-input.json")["tasks"]
    ):
        t: Row = record(value)
        key = t["group"]
        source = info[key.split(":")[-1]]
        check_source_identity(source)
        require(not has_heldout_record_identity(t), "protected suite identity")
        long.append(
            t
            | dict(
                id=key,
                category=key.split(":")[1].split("_")[-1] + "-" + t["category"],
                group=order([source["source"], source["src_id"]]),
                subject=source["sub_category"],
                family=string(source["source"]).split("/")[2],
            )
        )
    return long


def build(root: Path, out: Path, dialogs: list[Row], tok: Tokenizer) -> list[Row]:
    audit = Audit(root, tok)
    speed = [speed_row(r) for r in parquet_rows(root / QUAL)]
    groups = {r["id"]: r["group"] for r in speed}
    dev = dev_rows(root, tok, audit.banks)
    for r in dialogs:
        item = r | dict(
            family="authored" if r["part"] == "dev" else "speed",
            subject=r["category"],
            group=groups.get(r["id"], r["id"]),
        )
        if r["part"] == "dev":
            dev.append(materialize(item, tok, "multi") | dict(part="dev"))
        else:
            require(
                audit.take(item, "multi", r["part"]),
                f"follow-up excluded: {r['id']} {audit.counts}",
            )
    print("followups clear", flush=True)
    categories = sorted({r["category"] for r in speed})
    for part, k in (("public", 1), ("reference", 2)):
        for cat in categories:
            for scenario, n in (("general", 10), ("sampled", 6), ("thinking", 6)):
                if scenario == "thinking" and cat not in THINKING_CATEGORIES:
                    continue
                audit.fill(
                    speed,
                    scenario,
                    n * k if k == 1 else dict(general=16, thinking=10, sampled=12)[scenario],
                    part,
                    cat,
                )
    for i, cat in enumerate(categories):
        audit.fill(speed, "batch", 2 if i == 0 else 3, "batch", cat)
    print("qualitative clear", audit.counts, flush=True)
    for kind in KINDS:
        tools = raw_tools(root, kind)
        for part, n in (("public", 12), ("reference", 24)):
            audit.fill(tools, "tools", n, part, kind)
    print("BFCL clear", audit.counts, flush=True)
    frozen = root / "update-gate/frozen/workloads"
    long = long_pool(root)
    for cat in sorted({r["category"] for r in long}):
        audit.fill(long, "long", 4, "public", cat)
        audit.fill(long, "long", 8, "reference", cat)
    print("long clear", audit.counts, flush=True)
    agents = [
        record(t) | dict(family="openhands", subject="repository")
        for t in sequence(read_json(frozen / "agentic-replay.json")["tasks"])
    ]
    audit.fill(agents, "agentic", 30, "public", "agentic")
    audit.fill(agents, "agentic", 30, "reference", "agentic")
    blocked = set(
        sequence(read_json(root / "split-audit-1227/train-exclusions.json")["identities"])
    )
    extra = []
    for agent in islice(swe_rebench(root / "update-gate/inputs/trajectories.parquet"), 2500):
        if agent["split"] in blocked or agent["split"] in audit.denied or sensitive_text(agent):
            continue
        extra.append(agent | dict(group=agent["split"], family="openhands", subject="repository"))
        if len({r["group"] for r in extra}) >= 90:
            break
    audit.fill(extra, "agentic", 30, "reference", "agentic")
    write_json(
        out / "exclusions.json",
        dict(schema="bank-protection-v1", identities=sorted(audit.exclusions - audit.denied)),
    )
    (out / "texts.jsonl").write_bytes(b"".join(canonical_json({"text": s}) for s in audit.texts))
    write_json(
        out / "audit.json",
        dict(
            rejected=dict(audit.counts),
            banks=len(audit.banks),
            protected=len(audit.denied),
            groups=len(audit.groups),
            template=tok.template_sha256,
        ),
    )
    return sorted(audit.tasks + dev, key=lambda r: order(["run", r["id"]]))


REVIEW_PINS = {
    "calibration": "cd3f906d7264f0c78a855f12f04b8ffa525370b5c07d7f701735aeb2274d7e3f",
    "control": "c8bc41c0a4af6f05851f3ac602196facfb80eab6568f776216d19f19b65b13c3",
    "swaps": "05fcad1a15f6d70f8eb2b4435b6893d2fb6c2754e8223b84db9e8bba7bd7b0cb",
}


def review_banks(root: Path) -> dict[str, list[Row]]:
    banks: dict[str, list[Row]] = {}
    for kind, digest in REVIEW_PINS.items():
        path = root / "dataset-review-1227/review" / kind / "train.jsonl"
        require(sha256_file(path) == digest, "review bank changed")
        banks[kind] = list(json_rows(path))
    return banks


def verify_review(root: Path, out: Path) -> Row:
    shield = set(sequence(read_json(out / "exclusions.json")["identities"]))
    counts = {}
    for kind, rows in review_banks(root).items():
        for r in rows:
            keys = source_names(r) | text_fingerprints(r) | {string(r["token_sha256"])}
            require(not keys & shield, "screen bank overlaps evaluation")
        counts[kind] = len(rows)
    return dict(counts=counts, pins=REVIEW_PINS)
