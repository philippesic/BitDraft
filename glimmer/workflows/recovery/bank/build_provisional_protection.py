from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/home/philip/BitDraft")
sys.path.insert(0, str(ROOT))

from bitdraft.data.bank import text_fingerprints, user_turns
from bitdraft.data.protection import canonical_identity
from bitdraft.io import canonical_json, write_json

EVAL_ROOT = ROOT / "artifacts/recovery/eval"
ARCH = EVAL_ROOT / "archive-20261226"
RECON = EVAL_ROOT / "reconstructed"
PUB = EVAL_ROOT / "public-sources/update-gate/inputs"
OUT_DIR = ROOT / "artifacts/recovery/bank/provisional-protection"

AGENTIC_REPOS = (
    "DaveGamble/cJSON",
    "kgabis/parson",
    "benhoyt/inih",
    "d99kris/rapidcsv",
    "python-humanize/humanize",
    "hukkin/tomli",
    "mahmoud/boltons",
    "jmoiron/humanize",
)


def add_nonempty(sink: set[str], value: object) -> None:
    if isinstance(value, str):
        s = value.strip()
        if s:
            sink.add(s)


def add_repo(sink: set[str], repo: str) -> None:
    clean = repo.strip()
    if not clean:
        return
    low = clean.lower()
    sink.add("repository:" + low)
    sink.add(low)
    sink.add("project:" + clean)
    sink.add("project:" + low)


def add_swe_instance(sink: set[str], inst: str) -> None:
    clean = inst.strip()
    if not clean:
        return
    sink.add(clean)
    sink.add("swe-rebench:" + clean)
    sink.add("swe-rebench-" + canonical_identity({"key": clean})[:24])


def safe_source_key(value: str) -> bool:
    s = value.strip()
    return bool(s) and not s.isdigit()


def ingest_task_row(
    ids: set[str],
    texts: set[str],
    row: dict[str, object],
    *,
    include_texts: bool = True,
) -> None:
    add_nonempty(ids, row.get("id"))
    add_nonempty(ids, row.get("group"))
    add_nonempty(ids, row.get("token_sha256"))
    add_nonempty(ids, row.get("split"))
    sk = row.get("source_key")
    if isinstance(sk, str) and safe_source_key(sk):
        ids.add(sk.strip())
    for alias in row.get("aliases") or []:
        if isinstance(alias, str):
            add_nonempty(ids, alias)
            if alias.startswith("repository:"):
                add_repo(ids, alias.removeprefix("repository:"))
    anc = row.get("ancestry")
    if isinstance(anc, dict):
        ask = anc.get("source_key")
        if isinstance(ask, str) and safe_source_key(ask):
            ids.add(ask.strip())
        add_nonempty(ids, anc.get("token_sha256"))
        for alias in anc.get("aliases") or []:
            if isinstance(alias, str):
                add_nonempty(ids, alias)
                if alias.startswith("repository:"):
                    add_repo(ids, alias.removeprefix("repository:"))
        if anc.get("source") == "swe-rebench" and isinstance(ask, str):
            add_swe_instance(ids, ask)
    grp = row.get("group")
    if isinstance(grp, str):
        if grp.startswith("repository:"):
            add_repo(ids, grp.removeprefix("repository:"))
        elif grp.startswith("swe-rebench:"):
            add_swe_instance(ids, grp.removeprefix("swe-rebench:"))
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        ids.add(hashlib.sha256(canonical_json(msgs)).hexdigest())
        try:
            ids.update(text_fingerprints(row))
        except Exception:
            pass
        if include_texts:
            try:
                for turn in user_turns(row):
                    if turn.strip():
                        texts.add(turn)
            except Exception:
                pass


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ids: set[str] = {"heldout24"}
    texts: set[str] = set()
    used_sources: list[dict[str, object]] = []
    missing_sources: list[str] = [
        "artifacts/datasets/retained-he4broad-original/teacher-mount/exclusions.json (96 heldout24 opaque digests + legacy freezes)",
        "artifacts/prompt-sources/heldout-exclusions.json",
        "artifacts/split-audit-1227/train-exclusions.json (sha256: dc75941ff84b1ec5974e19e5d6d8e6c8a5461a2e5f1af1d47591162e6e7d51bd)",
        "artifacts/suite13/exclusions.json (sha256: ec9eeedb2bdd246f850d409b50c480db85cb9c425c3d73c1c8f65a0c5bfac646)",
        "artifacts/suite13/texts.jsonl (sha256: 22702b8a967bff26605239e9e5df4ad74c2a777154b647294438f7b9250b3cd2)",
        "artifacts/suite13-428-v2-ready/exclusions.json",
        "artifacts/suite13-428-v2-ready/texts.jsonl",
        "artifacts/isolation-audit-1227/ref2.jsonl (SNAPSHOT ac0075b9...)",
        "artifacts/suite13-428-v2-iso-final/spec-v2.json",
        "artifacts/release-qualification-01/runs/confirm-agentic/0-target/reserve-boltons-*/transcript.json",
    ]

    for repo in AGENTIC_REPOS:
        add_repo(ids, repo)

    # 1. Identity JSON files from archive + reconstructed eval + suite13-public
    id_files = [
        ARCH / "update-gate/frozen/gate-exclusions.json",
        ARCH / "update-gate/gate/gate-exclusions.json",
        ARCH / "overnight-1226/frozen-original/identities.json",
        RECON / "frozen-original/identities.json",
        RECON / "update-gate-frozen/gate-exclusions.json",
        ROOT / "artifacts/suite13-public/public-exclusions.json",
    ]
    for p in id_files:
        if p.is_file():
            data = load_json(p)
            raw_ids = data.get("identities", data) if isinstance(data, dict) else data
            before = len(ids)
            if isinstance(raw_ids, list):
                for x in raw_ids:
                    add_nonempty(ids, x)
            used_sources.append({"path": str(p), "new_ids": len(ids) - before, "new_texts": 0})

    # 2. Text JSONL files from reconstructed eval + suite13-public
    text_jsonl_files: list[Path] = []
    if RECON.is_dir():
        text_jsonl_files.extend(
            p
            for p in sorted(RECON.rglob("*.jsonl"))
            if p.name in ("text.jsonl", "texts.jsonl", "gate-texts.jsonl")
        )
    s13_pub_texts = ROOT / "artifacts/suite13-public/public-texts.jsonl"
    if s13_pub_texts.is_file():
        text_jsonl_files.append(s13_pub_texts)
    for p in text_jsonl_files:
        before_t = len(texts)
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if isinstance(row, dict) and isinstance(row.get("text"), str) and row["text"].strip():
                    texts.add(row["text"])
        used_sources.append({"path": str(p), "new_ids": 0, "new_texts": len(texts) - before_t})

    # 3. Reserved 60 SWE-rebench repos from update-gate/frozen/result.json
    ug_res = ARCH / "update-gate/frozen/result.json"
    if ug_res.is_file():
        before = len(ids)
        data = load_json(ug_res)
        if isinstance(data, dict):
            for key in ("reserved_repositories", "repositories", "reserved_repos"):
                val = data.get(key)
                if isinstance(val, list):
                    for r in val:
                        if isinstance(r, str):
                            add_repo(ids, r)
            # Also scan nested dicts for repository lists
            text_blob = json.dumps(data)
            for item in data.get("workloads", []) if isinstance(data.get("workloads"), list) else []:
                if isinstance(item, dict):
                    for r in item.get("repositories", []) or []:
                        if isinstance(r, str):
                            add_repo(ids, r)
        used_sources.append({"path": str(ug_res), "new_ids": len(ids) - before, "new_texts": 0})

    # 4. Archived + reconstructed workloads & panels (keep OpenHands SWE trajectories out of texts to avoid harness boilerplate false positives)
    workload_paths: list[tuple[Path, bool]] = []
    for base in (ARCH / "update-gate/frozen/workloads", RECON / "update-gate-frozen/workloads"):
        if base.is_dir():
            for p in sorted(base.glob("*.json")):
                include_t = p.name != "agentic-replay.json"
                workload_paths.append((p, include_t))
    for rel in (
        "claim-measurements-01/runs/control-panel/workload.json",
        "claim-measurements-01/runs/control-screen/workload.json",
        "release/onebit-compare/screen/workload.json",
        "release-qualification-01/runs/confirm-chat-writing/workload.json",
        "release-qualification-01/runs/confirm-coding-requests/workload.json",
        "release-qualification-01/runs/confirm-long-documents/workload.json",
        "release-qualification-01/runs/confirm-reasoning/workload.json",
        "release-qualification-01/runs/confirm-sampled/workload.json",
        "release-qualification-01/runs/confirm-thinking-on/workload.json",
        "release-qualification-01/specs/xml-slice-workload.json",
        "release-qualification-01/specs/xml-pilot-workload.json",
        "phase1-speed-packs/domains/react/eval.json",
        "phase1-speed-packs/domains/llamacpp/eval.json",
        "research-5080/data/docs/dev-origin.json",
        "research-5080/data/agent/dev-origin.json",
    ):
        p = ARCH / rel
        if p.is_file():
            workload_paths.append((p, rel not in ("release-qualification-01/specs/xml-slice-workload.json", "release-qualification-01/specs/xml-pilot-workload.json", "research-5080/data/agent/dev-origin.json")))
    for p in sorted((ARCH / "overnight-1226/bank1/panels2").glob("*.json")) if (ARCH / "overnight-1226/bank1/panels2").is_dir() else []:
        if p.name != "manifest.json" and not p.name.endswith("-short.json"):
            workload_paths.append((p, True))

    for p, include_t in workload_paths:
        before_i, before_t = len(ids), len(texts)
        data = load_json(p)
        rows = data.get("tasks", []) if isinstance(data, dict) else data if isinstance(data, list) else []
        for item in rows:
            if not isinstance(item, dict):
                continue
            anc = item.get("ancestry") if isinstance(item.get("ancestry"), dict) else {}
            is_swe = item.get("source") == "swe-rebench" or anc.get("source") == "swe-rebench"
            ingest_task_row(ids, texts, item, include_texts=(include_t and not is_swe))
        used_sources.append(
            {"path": str(p), "new_ids": len(ids) - before_i, "new_texts": len(texts) - before_t}
        )

    # 5. Public BFCL v3 files from eval recovery
    if PUB.is_dir():
        for p in sorted(PUB.glob("BFCL_v3_*.json")):
            before_i, before_t = len(ids), len(texts)
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        continue
                    add_nonempty(ids, row.get("id"))
                    q = row.get("question")
                    if isinstance(q, list):
                        for conv in q:
                            if isinstance(conv, list):
                                for msg in conv:
                                    if isinstance(msg, dict) and msg.get("role") == "user":
                                        content = msg.get("content")
                                        if isinstance(content, str) and content.strip():
                                            texts.add(content)
                                            ids.add(hashlib.sha256(content.encode("utf-8")).hexdigest())
                                            ids.add(hashlib.sha256(" ".join(content.split()).encode("utf-8")).hexdigest())
            used_sources.append(
                {"path": str(p), "new_ids": len(ids) - before_i, "new_texts": len(texts) - before_t}
            )

    # 6. Any reconstructed exclusions/texts under artifacts/recovery/eval/reconstructed
    if RECON.is_dir():
        for p in sorted(RECON.rglob("*exclusion*.json")):
            before_i = len(ids)
            data = load_json(p)
            raw_ids = data.get("identities", data) if isinstance(data, dict) else data
            if isinstance(raw_ids, list):
                for x in raw_ids:
                    add_nonempty(ids, x)
            used_sources.append({"path": str(p), "new_ids": len(ids) - before_i, "new_texts": 0})

    sorted_ids = sorted(ids)
    sorted_texts = sorted(texts)
    write_json(
        OUT_DIR / "identities.json",
        {
            "schema": "provisional-protection-identities-v1",
            "isolation_certified": False,
            "identities": sorted_ids,
        },
    )
    with (OUT_DIR / "texts.jsonl").open("w", encoding="utf-8") as f:
        for t in sorted_texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    write_json(
        OUT_DIR / "coverage.json",
        {
            "schema": "provisional-protection-coverage-v1",
            "isolation_certified": False,
            "identity_count": len(sorted_ids),
            "text_count": len(sorted_texts),
            "used_sources": used_sources,
            "missing_historical_sources": missing_sources,
        },
    )
    print(
        f"PROVISIONAL_PROTECTION_READY identities={len(sorted_ids)} texts={len(sorted_texts)} "
        f"sources={len(used_sources)} -> {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
