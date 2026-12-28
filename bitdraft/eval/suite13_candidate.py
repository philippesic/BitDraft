from collections import Counter
from itertools import islice
from pathlib import Path

from bitdraft.data.bank import comparison_texts, text_fingerprints
from bitdraft.data.isolation import SNAPSHOT, Clearance, ReviewReceipt
from bitdraft.data.overlap import aliases, identities
from bitdraft.data.protection import (
    canonical_identity,
    protected_names,
    sensitive_text,
    source_names,
)
from bitdraft.data.sources import candidate, swe_rebench
from bitdraft.data.tokenizer import Tokenizer, json_rows, parquet_rows
from bitdraft.eval.metrics import json_sha256
from bitdraft.eval.suite13 import (
    FIXED,
    INPUT_HASH,
    MODELS,
    SEED,
    TOKENIZER,
    Row,
    execute,
    pins,
    require,
    verify_files,
)
from bitdraft.eval.suite13_data import (
    CAPS,
    Audit,
    history_answers,
    long_pool,
    order,
    review_banks,
    user,
    verify_review,
)
from bitdraft.eval.suite13_roster import ROSTER_HASH, SIZES, roster
from bitdraft.io import (
    canonical_json,
    file_ref,
    parse_json,
    read_json,
    record,
    sequence,
    sha256_file,
    string,
    write_json,
)

CANDIDATE = Path(__file__).with_name("suite13-candidate.json")
CANDIDATE_HASH = "05c62fcfcd3d99f8265efddcfc20e4372edba9aa221c5bda9f96510825c75cf6"
WILDCHAT = "suite13-inputs/train-00000-of-00086.parquet"
WILDCHAT_HASH = "6df660dca78dd92b865bef09b928992ceb6c913b4f06082315876a5997ad2eaa"
REVISION = "c827c6df8fcf008219ffaffa4d1dd77491099367"
PAIRS = {
    "code": [1562, 6347, 11668, 14768, 22154, 30869],
    "writing": [85, 1272, 3838, 4408, 5176, 6599, 30145, 35634],
    "extraction": [3058, 6691, 9925, 11570, 20758, 29022],
    "reasoning": [30, 455, 5118, 5153, 28772, 36202],
    "science": [149, 2842, 20430, 27933, 28355, 28820],
}
PUBLIC = SIZES["public"] | dict(multi=48, long=48, agentic=60)


def followups(root: Path) -> list[Row]:
    selected = {i: category for category, rows in PAIRS.items() for i in rows}
    columns = ["conversation_hash", "language", "toxic", "redacted"]
    columns.extend(
        "conversation.list.element." + k for k in ("role", "toxic", "redacted", "content")
    )
    rows = []
    for i, raw in enumerate(parquet_rows(root / WILDCHAT, columns)):
        if i not in selected:
            continue
        turns = [record(t) for t in sequence(raw["conversation"])[:3]]
        require(
            raw["language"] == "English"
            and [t["role"] for t in turns] == ["user", "assistant", "user"]
            and all(t["toxic"] is False and t["redacted"] is False for t in [raw, *turns]),
            "invalid conversation",
        )
        key = string(raw["conversation_hash"])
        first, second = [user(string(t["content"]).strip()) for t in turns[::2]]
        require(not sensitive_text(dict(messages=[first, second])), "sensitive conversation")
        row = candidate("wildchat", key, key, selected[i], "followup", [first])
        rows.append(
            row
            | dict(
                family="wildchat",
                subject=selected[i],
                followup=second["content"],
                source_row_index=i,
            )
        )
    require(len(rows) == 32, "missing reviewed conversations")
    return sorted(rows, key=lambda r: order(["multi", r["id"]]))


def reserve(audit: Audit, root: Path, base: list[Row]) -> set[str]:
    origin = root / "suite13"
    shield = protected_names(origin / "exclusions.json")
    audit.groups.update(t["group"] for t in base)
    audit.denied.update(shield)
    for task in base:
        audit.denied.update(identities(task))
    texts = [string(r["text"]) for r in json_rows(origin / "texts.jsonl")]
    for raw in sequence(parse_json((origin / "history.json").read_text())):
        row = record(raw)
        if row["part"] == "dev":
            texts.extend(comparison_texts(row))
    for rows in review_banks(root).values():
        for row in rows:
            audit.denied.update(
                source_names(row) | text_fingerprints(row) | {string(row["token_sha256"])}
            )
            texts.extend(comparison_texts(row))
    for text in texts:
        audit.protect(text)
    return shield


def additions(root: Path, audit: Audit) -> dict[str, Row]:
    sources = {}
    for r in followups(root):
        require(audit.take(r, "history", "public"), f"excluded dialogue {r['id']} {audit.counts}")
        sources[r["id"]] = r
    long = long_pool(root)
    for cat in sorted({r["category"] for r in long}):
        audit.fill(long, "long", 4, "public", cat)
    sources.update({r["id"]: r for r in long})
    blocked = protected_names(root / "split-audit-1227/train-exclusions.json") | audit.denied
    blocked = {alias for key in blocked for alias in aliases(key)}
    agents = []
    for agent in islice(swe_rebench(root / "update-gate/inputs/trajectories.parquet"), 2500):
        if aliases(string(agent["split"])) & blocked or sensitive_text(agent):
            continue
        agents.append(agent | dict(group=agent["split"], family="openhands", subject="repository"))
    audit.fill(agents, "agentic", 30, "public", "agentic")
    sources.update({r["id"]: r for r in agents})
    return {
        t["id"]: sources[t["id"]]
        | dict(scenario="multi" if t["scenario"] == "history" else t["scenario"])
        for t in audit.tasks
    }


def workload(task: Row, source: Row) -> Row:
    ancestry = source.get("ancestry") or dict(
        source=source["source"], source_key=source["source_key"]
    )
    return dict(
        id=task["id"],
        group=task["group"],
        role="public",
        messages=source["messages"],
        tools=source.get("tools", []),
        ancestry=ancestry | dict(token_sha256=canonical_identity(dict(tokens=task["tokens"]))),
        scenario=task["scenario"],
        category=task["category"],
        output_cap=task["cap"],
        thinking=False,
    ) | {k: source[k] for k in ("split", "aliases", "followup", "source_row_index") if k in source}


def check_additions(base: list[Row], tasks: list[Row], pending: bool) -> None:
    all_rows = base + tasks
    for key in ("id", "group", "content", "tokens"):
        require(len({json_sha256(t[key]) for t in all_rows}) == len(all_rows), f"duplicate {key}")
    require(
        all(t["part"] == "public" and t["seed"] == 8101 for t in tasks), "unexpected part or seed"
    )
    require(
        all(
            t["cap"] == (1024 if t["scenario"] == "history" else CAPS[t["scenario"]])
            and t["input"] == len(t["tokens"])
            for t in tasks
        ),
        "unexpected cap or length",
    )
    for scenario, scale in (("multi", 2), ("long", 1), ("agentic", 1)):
        initial = Counter(
            t["category"] for t in base if t["part"] == "public" and t["scenario"] == scenario
        )
        actual = Counter(
            t["category"]
            for t in tasks
            if t["scenario"] == ("history" if pending and scenario == "multi" else scenario)
        )
        require(actual == {k: v * scale for k, v in initial.items()}, f"wrong {scenario} quotas")
    require(len(tasks) == 86, "unexpected additions")
    counts = Counter(
        "multi" if t["scenario"] == "history" else t["scenario"]
        for t in all_rows
        if t["part"] == "public"
    )
    require(counts == PUBLIC, "wrong candidate quotas")


def write_protection(
    root: Path, out: Path, tasks: list[Row], sources: dict[str, Row], audit: Audit, shield: set[str]
) -> list[Row]:
    imports = [workload(t, sources[t["id"]]) for t in tasks]
    write_json(out / "workloads.json", dict(schema=1, tasks=imports), indent=None)
    write_json(
        out / "exclusions.json",
        dict(
            schema="bank-protection-v1",
            identities=sorted(shield | (audit.exclusions - audit.denied)),
        ),
    )
    (out / "texts.jsonl").write_bytes(
        (root / "suite13/texts.jsonl").read_bytes()
        + b"".join(canonical_json({"text": s}) for s in audit.texts)
    )
    verify_review(root, out)
    return imports


def with_history(source: Row, answer: Row) -> Row:
    require(source["id"] == answer["id"] and source["scenario"] == "multi", "wrong history")
    (first,) = source["messages"]
    return {k: v for k, v in source.items() if k != "followup"} | dict(
        history=answer["signature"],
        messages=[
            first,
            dict(role="assistant", content=string(answer["answer"])),
            user(source["followup"]),
        ],
    )


def rows(path: Path) -> list[Row]:
    return [record(v) for v in sequence(read_json(path)["tasks"])]


def candidate_files(out: Path) -> dict[str, str]:
    require(
        sha256_file(CANDIDATE) == sha256_file(out / "candidate.json") == CANDIDATE_HASH,
        "unregistered v2 candidate",
    )
    files = {name: sha256_file(out / name) for name in record(read_json(CANDIDATE)["files"])}
    require(files == read_json(CANDIDATE)["files"], "v2 candidate files changed")
    return files


def history_receipt(root: Path, out: Path, review: ReviewReceipt) -> Row:
    files = candidate_files(out)
    review.require("workloads", files["workloads.json"])
    digest = review.suite("public")
    verify_review(root, out)
    verify_files(
        root,
        [
            name
            for name in pins()
            if name.startswith(FIXED) or name in (TOKENIZER, MODELS["target"])
        ],
    )
    return dict(
        schema="bitdraft-1.3-nvfp4-histories-v2",
        inputs=INPUT_HASH,
        candidate=CANDIDATE_HASH,
        plan=files["history-plan.json"],
        workloads=files["workloads.json"],
        isolation=digest,
        review=review.binding,
    )


def checked_histories(root: Path, out: Path, run: Path, *, measure: bool) -> list[Row]:
    clearance: ReviewReceipt
    if measure:
        clearance = Clearance()
        roster(root / "suite13")
    else:
        clearance = ReviewReceipt(record(read_json(run / "run.json")["review"]))
    receipt = history_receipt(root, out, clearance)
    plan = rows(out / "history-plan.json")
    require(
        len(plan) == 32
        and all(
            t["scenario"] == "history" and t["seed"] == 8101 and t["cap"] == 1024 for t in plan
        ),
        "expected 32 history requests",
    )
    if measure and not run.exists():
        run.mkdir(mode=0o700, parents=True)
        write_json(run / "run.json", receipt)
    require(read_json(run / "run.json") == receipt, "history stage changed")
    session = run / "session"
    binding = json_sha256(receipt)
    if measure and not session.exists():
        execute(root, session, "target", MODELS, plan, 1, binding)
    answers = history_answers(root, session, plan, binding)
    if measure:
        require(
            history_receipt(root, out, Clearance()) == receipt,
            "history clearance or inputs changed",
        )
    bound = receipt | dict(seal=sha256_file(session / "seal.json"), answers=json_sha256(answers))
    if measure and not (run / "complete.json").exists():
        write_json(run / "complete.json", bound)
    require(read_json(run / "complete.json") == bound, "history result changed")
    return answers


def assemble(root: Path, out: Path, base: list[Row], sources: dict[str, Row], run: Path) -> str:
    answers = checked_histories(root, out.parent, run, measure=False)
    receipt = file_ref(run / "complete.json", out)
    for row in answers:
        sources[row["id"]] = with_history(sources[row["id"]], row)
    out.mkdir(mode=0o700, exist_ok=False)
    with Tokenizer(root / TOKENIZER, root / MODELS["target"], out / "tokenize.log") as tok:
        audit = Audit(root, tok)
        shield = reserve(audit, root, base)
        for source in sources.values():
            require(
                audit.take(source, source["scenario"], "public"),
                f"excluded final input {source['id']} {audit.counts}",
            )
    check_additions(base, audit.tasks, False)
    shield.update(protected_names(out.parent / "exclusions.json"))
    write_protection(root, out, audit.tasks, sources, audit, shield)
    tasks = sorted(base + audit.tasks, key=lambda t: order(["run", t["id"]]))
    write_json(out / "tasks.json", dict(tasks=tasks), indent=None)
    result = dict(
        schema="bitdraft-1.3-nvfp4-assembly-v2",
        candidate=CANDIDATE_HASH,
        histories=sha256_file(run / "session/seal.json"),
        history_receipt=receipt,
        files={
            name: sha256_file(out / name)
            for name in ("tasks.json", "workloads.json", "exclusions.json", "texts.jsonl")
        },
    )
    return sha256_file(write_json(out / "assembly.json", result))


def prepare_candidate(root: Path, out: Path, histories: Path | None = None) -> Row:
    require(not out.exists(), "candidate needs a fresh directory")
    base = roster(root / "suite13")
    require(sha256_file(root / WILDCHAT) == WILDCHAT_HASH, "WildChat pin failed")
    verify_files(root, list(pins()))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with Tokenizer(root / TOKENIZER, root / MODELS["target"], out / "tokenize.log") as tok:
        audit = Audit(root, tok)
        shield = reserve(audit, root, base)
        sources = additions(root, audit)
    tasks = sorted(audit.tasks, key=lambda t: order(["run", t["id"]]))
    check_additions(base, tasks, True)
    imports = write_protection(root, out, tasks, sources, audit, shield)
    del audit
    plan = [
        {k: t[k] for k in ("id", "tokens", "scenario", "cap", "seed")}
        for t in tasks
        if t["scenario"] == "history"
    ]
    write_json(out / "history-plan.json", dict(tasks=plan), indent=None)
    write_json(
        out / "additions.json",
        dict(tasks=[t for t in tasks if t["scenario"] != "history"]),
        indent=None,
    )
    files = {
        name: sha256_file(out / name)
        for name in (
            "history-plan.json",
            "workloads.json",
            "additions.json",
            "exclusions.json",
            "texts.jsonl",
        )
    }
    result = dict(
        schema="bitdraft-1.3-nvfp4-candidate-v2",
        base=ROSTER_HASH,
        inputs=INPUT_HASH,
        isolation=SNAPSHOT,
        source=dict(
            repository="allenai/WildChat-4.8M",
            revision=REVISION,
            path=WILDCHAT,
            sha256=WILDCHAT_HASH,
        ),
        counts=SIZES | dict(public=PUBLIC),
        seed=SEED,
        caps=CAPS,
        files=files,
        template=tok.template_sha256,
        columns=["scenario", "category", "source_id", "group_sha256", "state", "sha256"],
        rows=[
            [
                "multi" if t["scenario"] == "history" else t["scenario"],
                t["category"],
                t["id"],
                json_sha256(t["group"]),
                "pending-history" if t["scenario"] == "history" else "rendered",
                json_sha256([t, w]),
            ]
            for t, w in zip(tasks, imports, strict=True)
        ],
    )
    require(
        sha256_file(CANDIDATE) == CANDIDATE_HASH and result == read_json(CANDIDATE),
        "candidate pin changed",
    )
    write_json(out / "candidate.json", result)
    assembly = (
        assemble(root, out / "assembled", base, sources, histories)
        if histories is not None
        else None
    )
    return dict(
        candidate=CANDIDATE_HASH,
        counts=result["counts"],
        assembly=assembly,
        missing_histories=len(plan) if assembly is None else 0,
        status="quarantined",
    )
