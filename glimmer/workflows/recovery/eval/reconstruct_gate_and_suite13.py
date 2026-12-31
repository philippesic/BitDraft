from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("/home/philip/BitDraft")
sys.path.insert(0, str(ROOT))

from bitdraft.data.protection import (
    canonical_identity,
    has_heldout_record_identity,
    sensitive_text,
    tool_families,
)
from bitdraft.data.sources import swe_rebench
from bitdraft.data.tokenizer import json_rows, parquet_rows
from bitdraft.eval.gate import (
    AGENT_CHARACTERS,
    THINKING_CATEGORIES,
    WORKLOADS,
    _by_name,
    _by_order,
    _gate_task,
    _order,
    balanced_general,
    convert_react,
    openhands_call,
    _object_types,
)
from bitdraft.eval.isolation13 import ARCHIVE
from bitdraft.eval.metrics import compact_json, json_sha256
from bitdraft.eval.suite13_candidate import PAIRS as WILDCHAT_PAIRS, WILDCHAT_HASH
from bitdraft.eval.suite13_data import DEV_DIALOGUES, KINDS, TURNS, order as s13_order, raw_tools, speed_row, user
from bitdraft.io import canonical_json, parse_json, read_json, record, sequence, sha256_file, string, write_json

EVAL = ROOT / "artifacts/recovery/eval"
ARC = EVAL / "archive-20261226"
PUB_GATE = EVAL / "public-sources/update-gate"
PUB_IN = PUB_GATE / "inputs"
RECON_GATE = EVAL / "reconstructed/update-gate-frozen"
SUITE13_PUB = ROOT / "artifacts/suite13-public"
SUITE13_IN = ROOT / "artifacts/suite13-inputs"

SEED = 9201


def reconstruct_frozen_gate() -> dict[str, object]:
    """Reconstruct frozen release-gate-v1 workloads + gate-texts.jsonl and verify exact SHA-256."""
    wl_dir = RECON_GATE / "workloads"
    wl_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {"workloads": {}, "other": {}}

    # Copy already-verified archived files
    for name in ("general-0", "general-1", "held-out-convention", "sampled", "thinking-on", "tool-calls"):
        src = ARC / f"update-gate/frozen/workloads/{name}.json"
        dst = wl_dir / f"{name}.json"
        shutil.copy2(src, dst)
        got = sha256_file(dst)
        report["workloads"][name] = {
            "path": str(dst),
            "bytes": dst.stat().st_size,
            "sha256": got,
            "matches_archive_pin": got == ARCHIVE[name],
            "matches_gate_v2_pin": got == WORKLOADS[name],
            "origin": "archive-20261226",
        }
    for fname in ("gate-exclusions.json", "result.json", "specification.json"):
        src = ARC / f"update-gate/frozen/{fname}"
        dst = RECON_GATE / fname
        shutil.copy2(src, dst)
        report["other"][fname] = {
            "path": str(dst),
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
            "origin": "archive-20261226",
        }

    # 1. Reconstruct long-input.json (pure CPU, no tokenizer needed)
    texts: list[str] = []
    qualitative = list(parquet_rows(PUB_IN / "qualitative/resolved.parquet"))
    assert len(qualitative) == 880
    for row in qualitative:
        texts.extend(string(v) for v in sequence(row["turns"]))

    long_rows = []
    for name in ("throughput_8k", "throughput_16k"):
        p = PUB_IN / name / "resolved.parquet"
        classes: dict[str, list[dict]] = {}
        for row in parquet_rows(p):
            classes.setdefault(string(row["category"]), []).append(row)
        for entropy, members in sorted(classes.items()):
            for row in sorted(members, key=_by_order("question_id", SEED))[:30]:
                key = f"speed-throughput:{name}:{string(row['question_id'])}"
                turns = [string(v) for v in sequence(row["turns"])]
                assert not any("FULL BENCHMARK DATA SHOULD BE FETCHED" in t for t in turns)
                texts.append(turns[0])
                long_rows.append(
                    _gate_task(
                        key,
                        key,
                        entropy,
                        "long-input",
                        [{"role": "user", "content": turns[0]}],
                        512,
                        "speed-bench-throughput",
                    )
                )
    long_path = wl_dir / "long-input.json"
    long_path.write_bytes(compact_json({"schema": 1, "tasks": long_rows}))
    got_long = sha256_file(long_path)
    report["workloads"]["long-input"] = {
        "path": str(long_path),
        "bytes": long_path.stat().st_size,
        "sha256": got_long,
        "matches_archive_pin": got_long == ARCHIVE["long-input"],
        "matches_gate_v2_pin": got_long == WORKLOADS["long-input"],
        "origin": "reconstructed-from-resolved-speed-bench",
    }

    # 2. Reconstruct gate-texts.jsonl (exact order: qualitative turns -> long_rows -> 6 BFCL files)
    for kind in ("simple", "multiple", "parallel", "parallel_multiple", "live_simple", "live_multiple"):
        for item in json_rows(PUB_IN / f"BFCL_v3_{kind}.json"):
            for turn in sequence(item["question"]):
                for part in sequence(turn):
                    texts.append(string(record(part)["content"]))
    gt_path = RECON_GATE / "gate-texts.jsonl"
    with gt_path.open("wb") as sink:
        for t in texts:
            if t.strip():
                sink.write(compact_json({"text": t}) + b"\n")
    got_gt = sha256_file(gt_path)
    report["other"]["gate-texts.jsonl"] = {
        "path": str(gt_path),
        "bytes": gt_path.stat().st_size,
        "sha256": got_gt,
        "matches_isolation_pin": got_gt == "41452242dc15f4bd007206da910fa620945e4b74c1e87c4f4904a0675f5b7083",
        "origin": "reconstructed-from-resolved-speed-bench-and-bfcl",
    }

    # 3. Reconstruct agentic-replay.json using archived cut counts from full-public/agentic-replay
    cuts_meta = json.loads((ARC / "update-gate/full-public/agentic-replay/target_request_cuts.json").read_text())
    prog = json.loads((ARC / "update-gate/full-public/agentic-replay/progress.json").read_text())
    target_rows = [r for r in prog["rows"] if r.get("arm") == "target"]
    assert len(target_rows) == 60
    cut_by_repo = {}
    for i, tr in enumerate(target_rows, 1):
        repo = tr["group"].removeprefix("repository:").lower()
        cut_by_repo[repo] = cuts_meta[str(i)]["cut_est"]

    agent_tools = [record(v) for v in sequence(parse_json((PUB_IN / "tools.json").read_text(encoding="utf-8")))]
    repositories: dict[str, list[str]] = {}
    for row in parquet_rows(PUB_IN / "trajectories.parquet", ["repo", "instance_id"]):
        repositories.setdefault(string(row["repo"]).lower(), []).append(string(row["instance_id"]))
    reserved = sorted(repositories, key=_by_name(SEED))[:60]
    chosen_instances = {min(repositories[name], key=_by_name(SEED)) for name in reserved}
    trajectories: dict[str, dict] = {}
    for row in parquet_rows(PUB_IN / "trajectories.parquet", ["repo", "instance_id", "trajectory"]):
        if string(row["instance_id"]) in chosen_instances:
            trajectories[string(row["repo"]).lower()] = row

    agentic = []
    for repository in reserved:
        trajectory = trajectories[repository]
        history: list[dict] = []
        cuts: list[int] = []
        size = 0
        for value in sequence(trajectory["trajectory"]):
            step = record(value)
            role = string(step["role"])
            content = step.get("content")
            text = content if isinstance(content, str) else ""
            if role == "assistant":
                if AGENT_CHARACTERS[0] <= size <= AGENT_CHARACTERS[1]:
                    cuts.append(len(history))
                message: dict = {"role": "assistant", "content": text}
                if step.get("tool_calls"):
                    message["tool_calls"] = [openhands_call(v) for v in sequence(step["tool_calls"])]
                history.append(message)
            elif role == "tool":
                history.append({"role": "tool", "content": text, "tool_call_id": str(step.get("tool_call_id", ""))})
            elif role in {"system", "user"}:
                history.append({"role": role, "content": text})
            size += len(text)
        instance = string(trajectory["instance_id"])
        expected_cut = cut_by_repo[repository]
        # Verify expected_cut is in eligible cuts; note consecutive tool messages merge in Qwen chat template,
        # so n_im_start - 1 can be <= cut if multiple consecutive tool responses share one user block!
        # Find the cut in `cuts` whose rendered <|im_start|> count equals expected_cut + 1!
        def qwen_im_start_blocks(msgs: list[dict]) -> int:
            blocks = 0
            prev_tool = False
            for m in msgs:
                if m["role"] == "tool":
                    if not prev_tool:
                        blocks += 1
                    prev_tool = True
                else:
                    blocks += 1
                    prev_tool = False
            return blocks

        # Try cuts in exact _order([instance, point], SEED) order matching qwen_im_start_blocks
        ordered_cuts = [pt for _, pt in sorted((_order([instance, pt], SEED), pt) for pt in cuts)]
        matching_cuts = [pt for pt in ordered_cuts if qwen_im_start_blocks(history[:pt]) == expected_cut]
        if not matching_cuts:
            raise ValueError(f"No matching cut for {repository}: expected_blocks={expected_cut}, cuts={[(pt, qwen_im_start_blocks(history[:pt])) for pt in ordered_cuts[:10]]}")
        cut = matching_cuts[0]
        agentic.append(
            _gate_task(
                "swe-rebench:" + instance,
                "repository:" + repository,
                "agentic",
                "agentic-replay",
                history[:cut],
                1024,
                "swe-rebench-openhands",
                agent_tools,
            )
        )

    agentic_path = wl_dir / "agentic-replay.json"
    agentic_path.write_bytes(compact_json({"schema": 1, "tasks": agentic}))
    got_ag = sha256_file(agentic_path)
    report["workloads"]["agentic-replay"] = {
        "path": str(agentic_path),
        "bytes": agentic_path.stat().st_size,
        "sha256": got_ag,
        "matches_archive_pin": got_ag == ARCHIVE["agentic-replay"],
        "matches_gate_v2_pin": got_ag == WORKLOADS["agentic-replay"],
        "origin": "reconstructed-from-trajectories-and-archived-cut-counts",
    }

    # Also verify general-0 + general-1 vs gate-v2 balanced_general
    general_v2 = []
    per_cat: dict[str, list[dict]] = {}
    for row in qualitative:
        per_cat.setdefault(string(row["category"]), []).append(row)
    for cat, rlist in sorted(per_cat.items()):
        for row in rlist:
            key = "speed:" + string(row["question_id"])
            general_v2.append(_gate_task(key, key, cat, "general", [{"role": "user", "content": string(sequence(row["turns"])[0])}], 1024, "speed-bench-qualitative"))
    bal = balanced_general(general_v2)
    for part in (0, 1):
        chunk = bal[part * 440 : (part + 1) * 440]
        p = wl_dir / f"general-{part}-v2-balanced.json"
        p.write_bytes(compact_json({"schema": 1, "tasks": chunk}))
        got = sha256_file(p)
        report["workloads"][f"general-{part}-v2-balanced"] = {
            "path": str(p),
            "bytes": p.stat().st_size,
            "sha256": got,
            "matches_gate_v2_pin": got == WORKLOADS[f"general-{part}"],
            "origin": "reconstructed-v2-balanced-from-resolved-speed-bench",
        }

    return report


def rebuild_public_suite13(gate_report: dict[str, object]) -> dict[str, object]:
    """Rebuild all public/reference/batch Suite13 v1 + v2 candidate source payloads without faking historical pins."""
    SUITE13_PUB.mkdir(parents=True, exist_ok=True)
    roster = read_json(ROOT / "bitdraft/eval/suite13-roster.json")
    cand = read_json(ROOT / "bitdraft/eval/suite13-candidate.json")

    # Build lookup tables from pinned public sources
    speed_by_id = {}
    speed_raw_by_id = {}
    for raw in parquet_rows(PUB_IN / "qualitative/resolved.parquet"):
        sr = speed_row(raw)
        speed_by_id[sr["id"]] = sr
        speed_raw_by_id[sr["id"]] = raw

    bfcl_by_id = {}
    for kind in KINDS:
        for item in json_rows(PUB_IN / f"BFCL_v3_{kind}.json"):
            questions = sequence(item["question"])
            tools = [dict(type="function", function=record(_object_types(f))) for f in sequence(item["function"])]
            messages = [record(m) for m in sequence(questions[0])]
            tid = "bfcl:" + string(item["id"])
            bfcl_by_id[tid] = dict(
                id=tid,
                category=kind,
                messages=messages,
                tools=tools,
                group=tool_families(tools)[0],
                family="bfcl:" + kind,
                subject=kind,
            )

    long_info = {
        r["question_id"]: r
        for s in (8, 16)
        for r in parquet_rows(PUB_IN / f"throughput_{s}k/resolved.parquet", ["question_id", "source", "src_id", "sub_category"])
    }
    long_by_id = {}
    for t in sequence(read_json(RECON_GATE / "workloads/long-input.json")["tasks"]):
        tr = record(t)
        key = tr["group"]
        src = long_info[key.split(":")[-1]]
        long_by_id[key] = tr | dict(
            id=key,
            category=key.split(":")[1].split("_")[-1] + "-" + tr["category"],
            group=s13_order([src["source"], src["src_id"]]),
            subject=src["sub_category"],
            family=string(src["source"]).split("/")[2],
        )

    gate_agentic_by_id = {}
    for t in sequence(read_json(RECON_GATE / "workloads/agentic-replay.json")["tasks"]):
        tr = record(t)
        gate_agentic_by_id[tr["id"]] = tr | dict(family="openhands", subject="repository")

    # Collect extra swe-rebench trajectories needed for suite13 v1 reference (30) and v2 candidate (30)
    need_swe_ids = {
        row[3] for row in roster["rows"] if row[1] == "agentic" and row[3].startswith("swe-rebench-")
    } | {
        row[2] for row in cand["rows"] if row[0] == "agentic"
    }
    swe_extra_by_id = {}
    for agent in islice(swe_rebench(PUB_IN / "trajectories.parquet"), 4000):
        if agent["id"] in need_swe_ids:
            swe_extra_by_id[agent["id"]] = agent | dict(group=agent["split"], family="openhands", subject="repository")
            if len(swe_extra_by_id) == len(need_swe_ids):
                break

    # WildChat-4.8M shard 0 for v2 candidate 32 follow-ups
    wc_path = SUITE13_IN / "train-00000-of-00086.parquet"
    assert sha256_file(wc_path) == WILDCHAT_HASH
    selected_wc = {i: cat for cat, idxs in WILDCHAT_PAIRS.items() for i in idxs}
    wc_cols = ["conversation_hash", "language", "toxic", "redacted"] + [
        "conversation.list.element." + k for k in ("role", "toxic", "redacted", "content")
    ]
    from bitdraft.data.sources import candidate as make_candidate
    wc_by_id = {}
    for i, raw in enumerate(parquet_rows(wc_path, wc_cols)):
        if i not in selected_wc:
            continue
        turns = [record(t) for t in sequence(raw["conversation"])[:3]]
        key = string(raw["conversation_hash"])
        first, second = [user(string(t["content"]).strip()) for t in turns[::2]]
        row = make_candidate("wildchat", key, key, selected_wc[i], "followup", [first])
        wc_by_id[row["id"]] = row | dict(
            family="wildchat",
            subject=selected_wc[i],
            followup=second["content"],
            source_row_index=i,
        )

    # Materialize v1 public/reference/batch tasks (1,006 rows; 52 dev rows documented as private/quarantined)
    v1_tasks = []
    v1_missing = []
    v1_dev_skipped = 0
    v1_authored_dev = []
    for part, scenario, category, source_id, seed, expected_input_tokens, expected_task_sha256 in roster["rows"]:
        if part == "dev":
            v1_dev_skipped += 1
            if source_id.startswith("dialogue-"):
                idx = int(source_id.split("-")[1])
                first, second = DEV_DIALOGUES[idx]
                v1_authored_dev.append(dict(
                    id=source_id, part="dev", scenario="multi", category="authored",
                    seed=seed, expected_input_tokens=expected_input_tokens,
                    expected_task_sha256=expected_task_sha256,
                    first_user=first, second_user=second,
                    state="pending-nvfp4-history",
                ))
            continue

        entry = None
        state = "source-reconstructed"
        if scenario in ("general", "sampled", "thinking", "batch"):
            src = speed_by_id.get(source_id)
            if src:
                entry = dict(src, thinking=(scenario == "thinking"))
        elif scenario == "multi":
            raw = speed_raw_by_id.get(source_id)
            if raw:
                sr = speed_by_id[source_id]
                entry = dict(
                    sr,
                    category=category,
                    first_user=raw["turns"][0],
                    second_user=raw["turns"][1],
                    messages=[user(raw["turns"][0])],
                    followup=raw["turns"][1],
                    thinking=False,
                )
                state = "pending-nvfp4-history"
        elif scenario == "tools":
            src = bfcl_by_id.get(source_id)
            if src:
                entry = dict(src, thinking=False)
        elif scenario == "long":
            src = long_by_id.get(source_id)
            if src:
                entry = dict(src, thinking=False)
        elif scenario == "agentic":
            src = gate_agentic_by_id.get(source_id) or swe_extra_by_id.get(source_id)
            if src:
                entry = dict(src, thinking=False)

        if entry is None:
            v1_missing.append((part, scenario, category, source_id))
            continue

        assert not has_heldout_record_identity(entry)
        v1_tasks.append(dict(
            part=part,
            scenario=scenario,
            category=category,
            id=source_id,
            group=entry["group"],
            seed=seed,
            cap=roster["caps"][scenario],
            expected_input_tokens=expected_input_tokens,
            expected_task_sha256=expected_task_sha256,
            state=state,
            messages=entry["messages"],
            tools=entry.get("tools", []),
            thinking=entry.get("thinking", False),
            **({"followup": entry["followup"]} if "followup" in entry else {}),
            **({"ancestry": entry["ancestry"]} if "ancestry" in entry else {}),
            **({"split": entry["split"]} if "split" in entry else {}),
        ))

    # Materialize v2 candidate 86 public additions
    v2_additions = []
    v2_missing = []
    for scenario, category, source_id, group_sha256, cand_state, cand_sha256 in cand["rows"]:
        entry = None
        state = "source-reconstructed"
        if scenario == "multi":
            src = wc_by_id.get(source_id)
            if src:
                entry = src
                state = "pending-nvfp4-history"
        elif scenario == "long":
            src = long_by_id.get(source_id)
            if src:
                entry = src
        elif scenario == "agentic":
            src = swe_extra_by_id.get(source_id)
            if src:
                entry = src

        if entry is None:
            v2_missing.append((scenario, category, source_id))
            continue
        assert json_sha256(entry["group"]) == group_sha256, f"group sha mismatch for {source_id}"
        v2_additions.append(dict(
            part="public",
            scenario=scenario,
            category=category,
            id=source_id,
            group=entry["group"],
            group_sha256=group_sha256,
            seed=8101,
            cap=cand["caps"][scenario],
            expected_candidate_sha256=cand_sha256,
            candidate_state=cand_state,
            state=state,
            messages=entry["messages"],
            tools=entry.get("tools", []),
            thinking=False,
            **({"followup": entry["followup"]} if "followup" in entry else {}),
            **({"source_row_index": entry["source_row_index"]} if "source_row_index" in entry else {}),
            **({"ancestry": entry["ancestry"]} if "ancestry" in entry else {}),
            **({"split": entry["split"]} if "split" in entry else {}),
        ))

    # Write reconstructed public Suite13 files (strictly non-canonical schema so never confused with full historical pins)
    v1_out = SUITE13_PUB / "suite13-v1-public-sources.json"
    write_json(v1_out, dict(
        schema="bitdraft-suite13-public-source-rebuild-v1",
        historical_identity_note="Public-source reconstruction only. Not byte-identical to historical artifacts/suite13/tasks.json because NVFP4 native tokenization, 48 public/ref NVFP4 turn-1 histories, and 48 private DEV bank rows are absent.",
        roster_sha256=sha256_file(ROOT / "bitdraft/eval/suite13-roster.json"),
        counts_by_part_scenario={f"{k[0]}/{k[1]}": v for k, v in sorted(Counter((t["part"], t["scenario"]) for t in v1_tasks).items())},
        counts_by_state=dict(Counter(t["state"] for t in v1_tasks)),
        dev_rows_skipped=v1_dev_skipped,
        authored_dev_dialogues=v1_authored_dev,
        missing_public_rows=v1_missing,
        tasks=v1_tasks,
    ), indent=None)

    v2_out = SUITE13_PUB / "suite13-v2-candidate-additions-sources.json"
    write_json(v2_out, dict(
        schema="bitdraft-suite13-v2-additions-source-rebuild-v1",
        historical_identity_note="Public-source reconstruction of all 86 v2 candidate additions verified by source_id and group_sha256 against suite13-candidate.json. Missing NVFP4 native tokenization and 32 NVFP4 turn-1 histories.",
        candidate_sha256=sha256_file(ROOT / "bitdraft/eval/suite13-candidate.json"),
        counts_by_scenario=dict(Counter(t["scenario"] for t in v2_additions)),
        counts_by_state=dict(Counter(t["state"] for t in v2_additions)),
        missing_rows=v2_missing,
        tasks=v2_additions,
    ), indent=None)

    # Also emit public-only exclusions & texts for immediate decontamination use
    pub_ids: set[str] = set()
    pub_texts: list[str] = []
    seen_t: set[str] = set()
    for t in v1_tasks + v2_additions:
        pub_ids.add(t["id"])
        pub_ids.add(t["group"])
        pub_ids.add(canonical_identity(t["messages"]))
        if t.get("split"):
            pub_ids.add(t["split"])
        if t["scenario"] in ("general", "thinking", "multi", "batch", "sampled") and not t["id"].startswith("wildchat-"):
            pub_ids.add("speed:" + t["id"])
        if t["scenario"] == "tools":
            pub_ids.update(tool_families(t["tools"]))
        if t["scenario"] == "agentic":
            repo = t["group"].removeprefix("repository:")
            pub_ids.add(repo)
            pub_ids.add("repository:" + repo)
            if t.get("ancestry", {}).get("source_key"):
                pub_ids.add(t["ancestry"]["source_key"])
        else:
            for m in t["messages"]:
                if m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].strip():
                    c = m["content"]
                    if c not in seen_t:
                        seen_t.add(c)
                        pub_texts.append(c)
            if isinstance(t.get("followup"), str) and t["followup"].strip():
                c = t["followup"]
                if c not in seen_t:
                    seen_t.add(c)
                    pub_texts.append(c)
    for d in v1_authored_dev:
        pub_ids.add(d["id"])
        for c in (d["first_user"], d["second_user"]):
            if c not in seen_t:
                seen_t.add(c)
                pub_texts.append(c)

    excl_out = SUITE13_PUB / "public-exclusions.json"
    write_json(excl_out, dict(schema="bank-protection-v1", identities=sorted(pub_ids)))
    texts_out = SUITE13_PUB / "public-texts.jsonl"
    texts_out.write_bytes(b"".join(canonical_json({"text": s}) for s in pub_texts))

    return dict(
        v1_reconstructed=len(v1_tasks),
        v1_missing=v1_missing,
        v1_dev_skipped=v1_dev_skipped,
        v1_authored_dev=len(v1_authored_dev),
        v1_states=dict(Counter(t["state"] for t in v1_tasks)),
        v2_reconstructed=len(v2_additions),
        v2_missing=v2_missing,
        v2_states=dict(Counter(t["state"] for t in v2_additions)),
        public_exclusions_count=len(pub_ids),
        public_texts_count=len(pub_texts),
        files={
            "v1": {"path": str(v1_out), "bytes": v1_out.stat().st_size, "sha256": sha256_file(v1_out)},
            "v2": {"path": str(v2_out), "bytes": v2_out.stat().st_size, "sha256": sha256_file(v2_out)},
            "exclusions": {"path": str(excl_out), "bytes": excl_out.stat().st_size, "sha256": sha256_file(excl_out)},
            "texts": {"path": str(texts_out), "bytes": texts_out.stat().st_size, "sha256": sha256_file(texts_out)},
        },
    )


def main() -> None:
    gate_rep = reconstruct_frozen_gate()
    print("=== FROZEN GATE RECONSTRUCTION ===")
    print(json.dumps(gate_rep, indent=2))
    s13_rep = rebuild_public_suite13(gate_rep)
    print("\n=== PUBLIC SUITE13 RECONSTRUCTION ===")
    print(json.dumps(s13_rep, indent=2))
    write_json(EVAL / "reconstructed/gate-and-suite13-report.json", {"gate": gate_rep, "suite13": s13_rep})


if __name__ == "__main__":
    main()
