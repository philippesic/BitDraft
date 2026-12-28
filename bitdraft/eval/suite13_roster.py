from collections import Counter
from pathlib import Path

from bitdraft.eval.metrics import json_sha256
from bitdraft.eval.suite13 import INPUT_HASH, SEED, Row, require
from bitdraft.eval.suite13_data import CAPS, DEV_CAPS
from bitdraft.io import read_json, record, sequence, sha256_file

ROSTER = Path(__file__).with_name("suite13-roster.json")
ROSTER_HASH = "552f0083580ddf4758c007cb0184c891fd4aecaca7015af250447c5bdeaff50e"
SIZES = {
    "public": dict(general=110, sampled=66, thinking=24, multi=16, long=24, agentic=30, tools=72),
    "reference": dict(
        general=176, sampled=132, thinking=40, multi=32, long=48, agentic=60, tools=144
    ),
    "batch": dict(batch=32),
    "dev": dict(general=12, sampled=12, thinking=6, multi=4, long=6, agentic=6, tools=6),
}


def manifest(tasks: list[Row], out: Path) -> Row:
    for part, sizes in SIZES.items():
        require(
            Counter(t["scenario"] for t in tasks if t["part"] == part) == sizes,
            f"incomplete {part}",
        )
    require(
        len(tasks)
        == sum(sum(s.values()) for s in SIZES.values())
        == len({t["id"] for t in tasks})
        == len({json_sha256(t["tokens"]) for t in tasks}),
        "unexpected or duplicate request",
    )
    require(
        all(t["cap"] == CAPS[t["scenario"]] and t["input"] == len(t["tokens"]) for t in tasks),
        "workload drift",
    )
    require(
        len({t["group"] for t in tasks}) == len(tasks),
        "group overlap",
    )
    for part in ("public", "reference"):
        sample = Counter(
            (t["category"], t["seed"])
            for t in tasks
            if t["part"] == part and t["scenario"] == "sampled"
        )
        require(
            len(sample) == 33
            and set(sample.values()) == {2 if part == "public" else 4}
            and {k[1] for k in sample} == {9201, 9202, 9203},
            "sampling imbalance",
        )
    return dict(
        schema="bitdraft-1.3-nvfp4-suite-v1",
        inputs=INPUT_HASH,
        seed=SEED,
        seeds=[9201, 9202, 9203],
        caps=CAPS,
        dev=DEV_CAPS,
        draws=10000,
        files={
            k: sha256_file(out / k)
            for k in ("exclusions.json", "texts.jsonl", "history.json", "audit.json")
        },
        tasks_sha256=json_sha256(tasks),
        columns=["part", "scenario", "category", "source_id", "seed", "input", "task_sha256"],
        rows=[
            [
                r["part"],
                r["scenario"],
                r["category"],
                r["id"],
                r["seed"],
                r["input"],
                json_sha256(r),
            ]
            for r in tasks
        ],
    )


def roster(out: Path) -> list[Row]:
    require(sha256_file(ROSTER) == ROSTER_HASH, "suite roster changed")
    tasks = [record(t) for t in sequence(read_json(out / "tasks.json")["tasks"])]
    require(manifest(tasks, out) == read_json(ROSTER), "unregistered tasks")
    return tasks
