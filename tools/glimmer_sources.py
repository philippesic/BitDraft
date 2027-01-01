from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import islice
from pathlib import Path

from bitdraft.data import bank, protection, sources
from bitdraft.data.conventions import apply
from bitdraft.io import canonical_json, sha256_bytes

from .glimmer_review import REPORT, ROOT, SPEC, Row, check_pin, inputs, require
from .glimmer_tokens import BANK


def signature(r: Row) -> str:
    if "prompt_sha256" in r:
        r = r | {"aliases": [a for a in r["aliases"] if a != r["prompt_sha256"]]}
    return protection.canonical_identity(
        {
            k: r.get(k)
            for k in (
                "source",
                "source_key",
                "group",
                "category",
                "subtype",
                "source_license",
                "messages",
                "tools",
                "source_tools",
                "split",
                "repo_name",
                "cut",
                "turn_count",
                "aliases",
                "prior_use",
            )
        }
    )


def restore(r: Row, src: Row, convention: str) -> str:
    r = json.loads(canonical_json(r))
    aliases = protection.source_names(r) | bank.text_fingerprints(r)
    original = r["tools"]
    if original:
        messages, tools = apply(convention, r["messages"], original)
        r = r | {"messages": messages, "tools": tools}
        if not tools:
            r["source_tools"] = original
        aliases.update(protection.source_names(r))
    r["aliases"] = sorted(aliases - {r["id"], r["group"], r["source_key"]})
    r["source_license"] = bank._require_canonical_license(r, src)
    return signature(r)


def replay(src: Row, expected: dict[str, tuple[str, str]]) -> tuple[str, int, int]:
    artifact = src["artifact"]
    path = Path("artifacts") / artifact["path"]
    check_pin(path, artifact["sha256"])
    require(path.stat().st_size == artifact["bytes"], "shard size")
    sources.approved_file(src["kind"], artifact["sha256"])
    sources.verify_companion(src["kind"], path.parent)
    adapter = sources.validate_source(src)
    total = len(expected)
    for row in islice(adapter(path), src["limit"]):
        name = str(row["id"])
        if name in expected:
            conv, digest = expected[name]
            if restore(row, src, conv) == digest:
                del expected[name]
        if not expected:
            break
    return artifact["sha256"], total, len(expected)


def main() -> None:
    inputs()
    spec = json.loads(SPEC.read_bytes())
    shards = {r["artifact"]["sha256"]: r for r in spec["sources"]}
    require(len(shards) == 114, "missing shard")
    index: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    for file in ["calibration.jsonl", "train.jsonl"]:
        with (BANK / file).open() as f:
            for r in map(json.loads, f):
                sha = r["source_sha256"]
                spec_row = shards[sha]
                require(
                    all(r[k] == spec_row[k] for k in ("repository", "revision", "license"))
                    and r["source_revision"] == r["revision"],
                    "bad provenance",
                )
                require(r["id"] not in index[sha], "duplicate shard ID")
                index[sha][r["id"]] = (r["convention"], signature(r))
    print("source index", sum(map(len, index.values())), flush=True)
    results: dict[str, list[int]] = {}
    with ProcessPoolExecutor(6) as pool:
        jobs = [
            pool.submit(replay, src, index[sha])
            for sha, src in sorted(shards.items(), key=lambda item: -len(index[item[0]]))
        ]
        for job in as_completed(jobs):
            sha, total, bad = job.result()
            print(
                "shards", len(results) + 1, shards[sha]["kind"], total, "missing", bad, flush=True
            )
            results[sha] = [total, bad]
    require(
        sum(t for t, b in results.values()) == 500064 and not any(b for t, b in results.values()),
        "source mismatch",
    )
    receipt = canonical_json(dict(prior=REPORT, shards=results))
    with (ROOT / "sources.json").open("xb") as sink:
        sink.write(receipt)
    print("SOURCES_COMPLETE", sha256_bytes(receipt))


if __name__ == "__main__":
    main()
