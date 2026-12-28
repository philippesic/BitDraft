from pathlib import Path

from bitdraft.data.bank import text_fingerprints
from bitdraft.data.isolation import Clearance, pinned
from bitdraft.data.protection import canonical_identity, protected_names
from bitdraft.data.tokenizer import Tokenizer
from bitdraft.eval.metrics import json_sha256
from bitdraft.eval.suite13 import MODELS, TOKENIZER, Row, require
from bitdraft.eval.suite13_candidate import (
    CANDIDATE_HASH,
    candidate_files,
    check_additions,
    checked_histories,
    rows,
    with_history,
    workload,
)
from bitdraft.eval.suite13_data import materialize, order
from bitdraft.eval.suite13_roster import ROSTER_HASH, roster
from bitdraft.io import read_json, sha256_file


def expanded_roster(root: Path, out: Path, stage: str) -> tuple[list[Row], Row]:
    active = Clearance()
    digest = active.suite(stage)
    files = candidate_files(out)
    active.require("workloads", files["workloads.json"])
    folder = out / "assembled"
    assembly = read_json(folder / "assembly.json")
    final = {
        k: sha256_file(folder / k)
        for k in ("tasks.json", "workloads.json", "exclusions.json", "texts.jsonl")
    }
    require(
        assembly["schema"] == "bitdraft-1.3-nvfp4-assembly-v2"
        and assembly["candidate"] == CANDIDATE_HASH
        and assembly["files"] == final,
        "unbound v2 assembly",
    )
    active.require("workloads", final["workloads.json"])
    complete = pinned(assembly["history_receipt"], folder)
    require(
        complete.name == "complete.json"
        and sha256_file(complete.parent / "session/seal.json") == assembly["histories"],
        "wrong history session",
    )
    answers = checked_histories(root, out, complete.parent, measure=False)
    base = roster(root / "suite13")
    sources = {r["id"]: r for r in rows(out / "workloads.json")}
    additions = rows(out / "additions.json")
    shield = protected_names(out / "exclusions.json")
    with Tokenizer(root / TOKENIZER, root / MODELS["target"], Path("/dev/null")) as tok:
        for answer in answers:
            source = sources[answer["id"]]
            require(source["scenario"] == "history", "unknown history")
            item = with_history(
                source | dict(scenario="multi", family="wildchat", subject=source["category"]),
                answer,
            )
            task = materialize(item, tok, "multi") | dict(part="public")
            require(task["input"] + task["cap"] + 8 < 32768, "history too long")
            shield.update(text_fingerprints(item))
            shield.add(canonical_identity(item["messages"]))
            shield.add(canonical_identity(dict(tokens=task["tokens"])))
            additions.append(task)
            sources[task["id"]] = workload(task, item)
    check_additions(base, additions, False)
    tasks = sorted(base + additions, key=lambda r: order(["run", r["id"]]))
    require(
        json_sha256(rows(folder / "tasks.json")) == json_sha256(tasks),
        "v2 tasks disagree with sealed inputs",
    )
    imports = rows(folder / "workloads.json")
    expected = {r["id"]: r for r in imports}
    require(
        len(expected) == len(imports) == 86 and json_sha256(expected) == json_sha256(sources),
        "v2 isolation inputs differ from tasks",
    )
    require(
        shield <= protected_names(folder / "exclusions.json")
        and (out / "texts.jsonl").read_bytes() == (folder / "texts.jsonl").read_bytes(),
        "candidate protection changed",
    )
    return tasks, dict(
        schema="bitdraft-1.3-nvfp4-stage-v2",
        base=ROSTER_HASH,
        candidate=CANDIDATE_HASH,
        roster=sha256_file(folder / "assembly.json"),
        histories=sha256_file(complete),
        pending=files["workloads.json"],
        workloads=final["workloads.json"],
        isolation=digest,
    )
