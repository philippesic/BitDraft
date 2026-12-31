from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("/home/philip/BitDraft")
sys.path.insert(0, str(ROOT))

from bitdraft.data.bank import text_fingerprints
from bitdraft.data.protection import ProtectedCode, canonical_identity, source_names
from bitdraft.io import canonical_json, read_json, record, sequence, sha256_file, string, write_json

EVAL = ROOT / "artifacts/recovery/eval"
ARC = EVAL / "archive-20261226"
GIT = EVAL / "git-history/archive_pre-cleanup"
PUB_IN = EVAL / "public-sources/update-gate/inputs"
RECON_GATE = EVAL / "reconstructed/update-gate-frozen"
FROZEN_ORIG = EVAL / "reconstructed/frozen-original"
SUITE13_PUB = ROOT / "artifacts/suite13-public"
OUT = EVAL / "protection"


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_source_key(value: str) -> bool:
    s = value.strip()
    return bool(s) and not s.isdigit()


def add_nonempty(sink: set[str], value: object) -> None:
    if isinstance(value, str) and value.strip():
        sink.add(value.strip())


def add_text_hashes(sink: set[str], text: str) -> None:
    if not text.strip():
        return
    sink.add(hashlib.sha256(text.encode("utf-8")).hexdigest())
    sink.add(hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest())


def add_repo_identities(sink: set[str], repo: str) -> None:
    clean = repo.strip()
    if not clean:
        return
    lower = clean.lower()
    sink.update({"repository:" + lower, lower, "project:" + clean, "project:" + lower})


def add_swe_instance(sink: set[str], instance_id: str) -> None:
    clean = instance_id.strip()
    if not clean:
        return
    sink.update({clean, "swe-rebench:" + clean, "swe-rebench-" + canonical_identity({"key": clean})[:24]})


def user_turns(row: dict) -> list[str]:
    out = []
    for m in sequence(row.get("messages", [])):
        mr = record(m)
        if mr.get("role") == "user" and isinstance(mr.get("content"), str) and mr["content"].strip():
            out.append(mr["content"])
    return out


def add_task_identities(sink: set[str], row: dict, include_text_fps: bool = True) -> None:
    add_nonempty(sink, row.get("id"))
    add_nonempty(sink, row.get("group"))
    add_nonempty(sink, row.get("token_sha256"))
    add_nonempty(sink, row.get("split"))
    sk = row.get("source_key")
    if isinstance(sk, str) and safe_source_key(sk):
        sink.add(sk.strip())
    for alias in row.get("aliases") or []:
        add_nonempty(sink, alias)
        if isinstance(alias, str) and alias.startswith("repository:"):
            add_repo_identities(sink, alias.removeprefix("repository:"))
    anc = row.get("ancestry")
    if isinstance(anc, dict):
        ask = anc.get("source_key")
        if isinstance(ask, str) and safe_source_key(ask):
            sink.add(ask.strip())
        add_nonempty(sink, anc.get("token_sha256"))
        for alias in anc.get("aliases") or []:
            add_nonempty(sink, alias)
            if isinstance(alias, str) and alias.startswith("repository:"):
                add_repo_identities(sink, alias.removeprefix("repository:"))
        if anc.get("source") == "swe-rebench" and isinstance(ask, str):
            add_swe_instance(sink, ask)
    gv = row.get("group")
    if isinstance(gv, str):
        if gv.startswith("glaive:"):
            idx = gv.removeprefix("glaive:")
            if idx:
                sink.add("glaive-" + canonical_identity({"key": idx})[:24])
        elif gv.startswith("repository:"):
            add_repo_identities(sink, gv.removeprefix("repository:"))
        elif gv.startswith("swe-rebench:"):
            add_swe_instance(sink, gv.removeprefix("swe-rebench:"))
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        sink.add(canonical_identity(msgs))
        if include_text_fps:
            sink.update(text_fingerprints(row))


def add_user_texts(sink: set[str], row: dict, first_only: bool = False) -> None:
    turns = user_turns(row)
    for t in (turns[:1] if first_only else turns):
        if t.strip():
            sink.add(t)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    identities: set[str] = {"heldout24"}
    texts: set[str] = set()
    buckets: dict[str, dict[str, object]] = {}

    def run_bucket(name: str, fn) -> None:
        bi, bt = len(identities), len(texts)
        meta = fn() or {}
        buckets[name] = {
            "new_identities": len(identities) - bi,
            "new_texts": len(texts) - bt,
            **meta,
        }

    # Buckets 1 & 2 are IRRECOVERABLE (documented explicitly)
    buckets["legacy_exclusions_and_heldout24"] = {
        "status": "MISSING_IRRECOVERABLE",
        "missing_file": "artifacts/datasets/retained-he4broad-original/teacher-mount/exclusions.json (sha256 987919b0...)",
        "historical_new_identities": 21458,
        "historical_new_texts": 0,
        "note": "Contained 24 heldout24 opaque records (96 identity digests across 8 GSM8K, 8 MBPP, 8 Dolly), w1a-public-freeze-002 (384 rows), continuous-w1ax/freeze-002 (2,004 rows), old_matrix-exclusions (164 rows), modern-development (12 rows), consumed-natural-inputs (24 rows).",
    }
    buckets["early_confirmation_natural_replay"] = {
        "status": "MISSING_IRRECOVERABLE",
        "missing_file": "artifacts/datasets/retained-he4broad-original/teacher-mount/runs/w1a8-modern-protected-20261103-01/natural-replay-confirmation01/inputs01/manifest.json",
        "historical_new_identities": 24,
        "historical_new_texts": 24,
    }

    # Bucket 3: prior_dev_bank_v8
    def b3():
        for rel in (
            "claim-measurements-01/runs/control-panel/workload.json",
            "claim-measurements-01/runs/control-screen/workload.json",
        ):
            for row in sequence(record(load_json(ARC / rel))["tasks"]):
                add_task_identities(identities, record(row), True)
                add_user_texts(texts, record(row))
        return {"status": "RECOVERED_EXACT"}
    run_bucket("prior_dev_bank_v8", b3)

    # Bucket 4: prior_dev_retrain_v1_and_diagnostics
    def b4():
        for row in sequence(record(load_json(ARC / "release/onebit-compare/screen/workload.json"))["tasks"]):
            r = record(row)
            anc = r.get("ancestry") if isinstance(r.get("ancestry"), dict) else {}
            is_swe = anc.get("source") == "swe-rebench"
            add_task_identities(identities, r, True)
            if not is_swe:
                add_user_texts(texts, r)
        for row in sequence(load_json(ARC / "research-5080/data/docs/dev-origin.json")):
            r = record(row)
            add_task_identities(identities, r, True)
            add_user_texts(texts, r)
        for row in sequence(load_json(ARC / "research-5080/data/agent/dev-origin.json")):
            add_task_identities(identities, record(row), False)
        return {"status": "RECOVERED_EXACT"}
    run_bucket("prior_dev_retrain_v1_and_diagnostics", b4)

    # Bucket 5: speed_pack_eval_sets
    def b5():
        for rel in ("phase1-speed-packs/domains/react/eval.json", "phase1-speed-packs/domains/llamacpp/eval.json"):
            for row in sequence(load_json(ARC / rel)):
                r = record(row)
                add_task_identities(identities, r, True)
                add_user_texts(texts, r)
        return {"status": "RECOVERED_EXACT"}
    run_bucket("speed_pack_eval_sets", b5)

    # Bucket 6: confirmation_requests_120
    def b6():
        for name in (
            "confirm-chat-writing",
            "confirm-coding-requests",
            "confirm-long-documents",
            "confirm-reasoning",
            "confirm-sampled",
            "confirm-thinking-on",
        ):
            for row in sequence(record(load_json(ARC / f"release-qualification-01/runs/{name}/workload.json"))["tasks"]):
                r = record(row)
                add_task_identities(identities, r, True)
                add_user_texts(texts, r)
        sl = record(load_json(GIT / "results/scenario-benchmark-levels-result.json"))
        for rid in sequence(record(record(sl["confirmation"])["access"]).get("rejected", [])):
            add_nonempty(identities, rid)
        return {"status": "RECOVERED_EXACT"}
    run_bucket("confirmation_requests_120", b6)

    # Bucket 7: agentic_dev_and_boltons_confirmation
    def b7():
        ac = record(load_json(GIT / "benchmarks/definitions/agentic-coding-v1.json"))
        for p in sequence(ac["projects"]):
            pr = record(p)
            add_repo_identities(identities, string(pr["repository"]))
            add_nonempty(identities, pr.get("revision"))
            for line in sequence(pr.get("first_commits", [])):
                parts = string(line).split()
                if parts:
                    add_nonempty(identities, parts[0])
        add_repo_identities(identities, "jmoiron/humanize")
        for tm in sequence(ac["tasks"]):
            add_nonempty(identities, record(tm).get("id"))
        for rel in ("release-qualification-01/specs/xml-slice-workload.json", "release-qualification-01/specs/xml-pilot-workload.json"):
            for row in sequence(record(load_json(ARC / rel))["tasks"]):
                r = record(row)
                add_task_identities(identities, r, True)
                add_user_texts(texts, r, first_only=True)
        bdir = ARC / "release-qualification-01/runs/confirm-agentic/0-target"
        for td in sorted(p for p in bdir.iterdir() if p.is_dir() and p.name.startswith("reserve-boltons-")):
            identities.add(td.name)
            tr = record(load_json(td / "transcript.json"))
            msgs = [record(v) for v in sequence(tr.get("messages", []))]
            first_users = [m for m in msgs if m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].strip()][:1]
            if first_users:
                ft = string(first_users[0]["content"])
                add_text_hashes(identities, ft)
                identities.add(canonical_identity(first_users))
                texts.add(ft)
        return {"status": "RECOVERED_EXACT"}
    run_bucket("agentic_dev_and_boltons_confirmation", b7)

    # Bucket 8: release_gate_frozen_and_prior
    def b8():
        for ex_path in (RECON_GATE / "gate-exclusions.json", ARC / "update-gate/gate/gate-exclusions.json"):
            for item in sequence(record(load_json(ex_path))["identities"]):
                add_nonempty(identities, item)
                if isinstance(item, str):
                    if item.startswith("repository:"):
                        add_repo_identities(identities, item.removeprefix("repository:"))
                    elif item.startswith("swe-rebench:"):
                        add_swe_instance(identities, item.removeprefix("swe-rebench:"))
        fres = record(load_json(RECON_GATE / "result.json"))
        for repo in sequence(fres["reserved_repositories"]):
            add_repo_identities(identities, string(repo))
        for line in (RECON_GATE / "gate-texts.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            txt = string(record(json.loads(line))["text"])
            if txt.strip():
                texts.add(txt)
                add_text_hashes(identities, txt)
        for wp in sorted((RECON_GATE / "workloads").glob("*.json")):
            if wp.name.endswith("-v2-balanced.json"):
                continue
            is_ag = wp.name == "agentic-replay.json"
            is_re = wp.name == "held-out-convention.json"
            for row in sequence(record(load_json(wp))["tasks"]):
                r = record(row)
                add_task_identities(identities, r, include_text_fps=not is_ag)
                if not is_ag and not is_re:
                    add_user_texts(texts, r)
        for row in sequence(record(load_json(ARC / "update-gate/gate/workloads/tool-calls.json"))["tasks"]):
            r = record(row)
            add_task_identities(identities, r, True)
            add_user_texts(texts, r)
        return {"status": "RECOVERED_EXACT"}
    run_bucket("release_gate_frozen_and_prior", b8)

    # Bucket 9: bfcl_v3_all_7_files
    def b9():
        for name in ("live_multiple", "live_simple", "multi_turn_base", "multiple", "parallel", "parallel_multiple", "simple"):
            p = PUB_IN / f"BFCL_v3_{name}.json"
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = record(json.loads(line))
                identities.add("bfcl:" + string(item["id"]))
                for turn in sequence(item["question"]):
                    for part in sequence(turn):
                        c = record(part).get("content")
                        if isinstance(c, str) and c.strip():
                            texts.add(c)
                            add_text_hashes(identities, c)
                            identities.add(canonical_identity([{"role": "user", "content": c}]))
        return {"status": "RECOVERED_EXACT"}
    run_bucket("bfcl_v3_all_7_files", b9)

    # Bucket 10: speed_bench_full_fingerprints
    def b10():
        for prefix, rel in (
            ("speed:", "qualitative/resolved.parquet"),
            ("speed-throughput:throughput_8k:", "throughput_8k/resolved.parquet"),
            ("speed-throughput:throughput_16k:", "throughput_16k/resolved.parquet"),
        ):
            table = pq.read_table(PUB_IN / rel, columns=["question_id", "turns"])
            for qid, turns in zip(table["question_id"].to_pylist(), table["turns"].to_pylist(), strict=True):
                if isinstance(qid, str) and qid.strip():
                    identities.add(prefix + qid.strip())
                if isinstance(turns, list):
                    for t in turns:
                        if isinstance(t, str) and t.strip():
                            add_text_hashes(identities, t)
                            identities.add(canonical_identity([{"role": "user", "content": t}]))
        return {"status": "RECOVERED_EXACT"}
    run_bucket("speed_bench_full_fingerprints", b10)

    # Additional recovered buckets (post-Dec-26 protection):
    # Bucket 11: frozen-original 100 authored DEV prompts (EXACT verified)
    def b11():
        for item in sequence(record(load_json(FROZEN_ORIG / "identities.json"))["identities"]):
            add_nonempty(identities, item)
        for line in (FROZEN_ORIG / "text.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = string(record(json.loads(line))["text"])
                if t.strip():
                    texts.add(t)
        return {"status": "RECOVERED_EXACT"}
    run_bucket("frozen_original_authored_dev_100", b11)

    # Bucket 12: overnight-1226/bank1/panels2 surviving private DEV panels
    def b12():
        p2dir = ARC / "overnight-1226/bank1/panels2"
        panel_files = sorted(
            p for p in p2dir.glob("*.json")
            if p.name != "manifest.json" and not p.name.endswith("-short.json") and not p.name.endswith("-long.json")
        )
        for p in panel_files:
            for row in sequence(record(load_json(p))["tasks"]):
                r = record(row)
                anc = r.get("ancestry") if isinstance(r.get("ancestry"), dict) else {}
                is_swe = anc.get("source") == "swe-rebench" or str(r.get("group", "")).startswith("repository:")
                add_task_identities(identities, r, True)
                if not is_swe:
                    add_user_texts(texts, r)
        return {"status": "PARTIAL_RECOVERED", "files_count": len(panel_files), "missing_from_archive": ["agentic.json", "documents.json"]}
    run_bucket("overnight_1226_bank1_panels2", b12)

    # Bucket 13: Public Suite13 v1 + v2 candidate additions (public/reference/batch + WildChat-4.8M 32 + 60 SWE repos)
    def b13():
        for item in sequence(record(load_json(SUITE13_PUB / "public-exclusions.json"))["identities"]):
            add_nonempty(identities, item)
        for line in (SUITE13_PUB / "public-texts.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = string(record(json.loads(line))["text"])
                if t.strip():
                    texts.add(t)
        return {"status": "RECOVERED_PUBLIC_ONLY", "note": "Covers all 1,006 v1 public/reference/batch + 86 v2 public additions + 4 authored DEV dialogues; excludes 48 missing private bank DEV rows and NVFP4 token_sha256."}
    run_bucket("suite13_public_v1_and_v2", b13)

    # Write recovered protection set (explicitly versioned/named as recovery union, NOT pretending to be historical 32826455...)
    id_list = sorted(identities)
    txt_list = sorted(texts)
    id_path = OUT / "recovered-identities.json"
    txt_path = OUT / "recovered-texts.jsonl"
    write_json(id_path, {"schema": "bank-protection-v1", "identities": id_list}, indent=None)
    with txt_path.open("wb") as sink:
        for t in txt_list:
            sink.write(canonical_json({"text": t}))

    # Self-check ProtectedCode loads cleanly
    pc = ProtectedCode(txt_list)
    summary = {
        "schema": "bitdraft-eval-protection-recovery-v1",
        "historical_identity_note": "Partial recovery union of all surviving archived/reconstructed evaluation protection buckets. NOT byte-identical to historical overnight-1226/protection/identities.json (32826455...) or split-audit-1227/train-exclusions.json (dc75941f...) because legacy heldout24/freeze exclusions (21,458 IDs) and private Dec 27-28 DEV/bank ledgers are irrecoverable on this host.",
        "identities_count": len(id_list),
        "texts_count": len(txt_list),
        "identities_file": {"path": str(id_path), "bytes": id_path.stat().st_size, "sha256": sha256_file(id_path)},
        "texts_file": {"path": str(txt_path), "bytes": txt_path.stat().st_size, "sha256": sha256_file(txt_path)},
        "protected_code_loaded": len(pc.sizes) == len(txt_list),
        "buckets": buckets,
    }
    write_json(OUT / "provenance.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "buckets"}, indent=2))
    for bname, binfo in buckets.items():
        print(f"  {bname}: {binfo}")


if __name__ == "__main__":
    main()
