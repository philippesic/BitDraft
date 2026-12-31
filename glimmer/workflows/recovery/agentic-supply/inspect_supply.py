import copy
import hashlib
import json
import os
import resource
import sys
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

D = Path(__file__).resolve().parent
R = D.parent
sys.path[:0] = [
    str(R / p) for p in ("agentic-audit", "official-run/deps", "writer", "screen-tokenize")
]
import census as C
import bridge
import prompts

PINS = {
    "open-thoughts/OpenThoughts-Agent-v1-SFT": "c5dc896981f4e3b7c5382669b1d1be0bc4b6a1a6",
    "open-thoughts/OpenThoughts-Agent-SFT-100K": "45fb28fcc38d352133cb28a1c8a43a2f14fea97b",
    "open-thoughts/AgentTrove": "b395a4307a2bc9950a90dc899438f149e115fc60",
    "m-a-p/TerminalTraj": "5c1823f4a8b9ca0cf02c27d2db52c5b35b53a308",
    "Lite-Coder/LiteCoder-Terminal-SFT": "6acdbbdb29979e4b8ea717b12accc8214606d087",
    "nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1": "fa49987e66b5e6aae580c4b25a72de5fe9a63b0e",
}
V1 = next(iter(PINS))
TASKS = [0, 1000, 1001, 1004, 1005, 1006, 1007, 1008, 1009, 100, 1010, 1011, 1013]
SPEC = json.loads(C.A.SPEC.read_bytes())
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert SPEC["output_caps"]["agentic"] == 768 and SPEC["production"]["thinking_output_cap"] == 2048
assert prompts.SLOT == 4096
bridge.pins()
for _ in C.qstream():
    pass
cal = [json.loads(line) for line in (C.BANK / "calibration.jsonl").open()]
pending = []
protected = [r for r in cal if r["source"] == C.TER]
assert len(cal) == 64 and len(protected) == 6
prefix = C.parse(protected[0])[0]
assert all(C.parse(r)[0] == prefix for r in protected)
witness = C.A.words(prefix)[:24]
assert len(witness) == 24
assert tuple(witness[:16]) in set(
    tuple(C.A.words(t)[:16]) for r in protected for t in C.A.contents(r)
)
tok = prompts.Official()
out = dict(
    report_sha256=C.sha256_file(C.R / "report.json"),
    protocol_sha256=C.PRE,
    tokenizer=prompts.TOKENIZER,
    template=tok.template_sha256,
    samples={},
    preview_bytes=0,
)
diagnostic = Counter()
totals = {"plain": [], "thinking": []}
history_hash = hashlib.sha256()
for repo, rev in PINS.items():
    url = f"https://datasets-server.huggingface.co/first-rows?dataset={repo}&config=default&split=train"
    with urlopen(url, timeout=12) as f:
        assert f.headers["x-revision"] == rev
        data = f.read(2000000)
    assert len(data) < 2000000
    out["preview_bytes"] += len(data)
    rows = json.loads(data)["rows"]
    pin = C.protection.canonical_identity({"rows": rows})
    count = Counter()
    for index, wrapped in enumerate(rows):
        x = wrapped["row"]
        assert wrapped["row_idx"] == index
        if wrapped["truncated_cells"]:
            count["truncated_preview_rows"] += 1
        params = x.get("responses_create_params")
        conv = (
            x.get("conversations")
            or x.get("messages")
            or (params.get("input") if isinstance(params, dict) else None)
        )
        if not isinstance(conv, list) or not conv:
            count["unreadable"] += 1
            continue
        first = conv[0].get("content") or conv[0].get("value")
        count["readable_openings"] += 1
        count["exact_2838"] += C.digest(first[:2838]) == C.PRE
        count["same_initial_24"] += C.A.words(first[:1000])[:24] == witness
        if repo != V1:
            continue
        assert len(rows) == len(TASKS) and not wrapped["truncated_cells"]
        assert x["task"] == "task_" + str(TASKS[index]) and x["trial_name"].startswith(
            x["task"] + "__"
        )
        assert x["agent"] == "terminus-2" and x["model"] == "QuantTrio/GLM-4.6-AWQ"
        assert not C.sources.CLOSED_MODEL_GENERATORS.search(x["model"])
        assert len(conv) >= 4 and len(conv) % 2 == 0
        assert all(
            set(m) == {"role", "content"}
            and m["role"] == ("user", "assistant")[i % 2]
            and isinstance(m["content"], str)
            and m["content"].strip()
            for i, m in enumerate(conv)
        )
        assert first.startswith(prefix)
        history = conv[:-1]
        raw = C.sources.candidate(
            "openthoughts-agent-v1-sft",
            x["task"],
            x["task"],
            "agentic",
            "terminal_turn",
            history,
            source_license="apache-2.0",
        )
        raw.update(
            source_row=x,
            aliases=[x[k] for k in ("task", "trial_name", "episode", "run_id")],
            source_sha256=pin,
            source_revision=rev,
            revision=rev,
            repository=repo,
            role="train",
            ancestry="unverified",
            convention="native",
            license="apache-2.0",
            trajectory_sha256=C.protection.canonical_identity(conv),
            cut=len(history),
        )
        assert C.bank.text_of(raw).startswith(first) and first in C.bank.comparison_texts(raw)
        chars = sum(len(m["content"]) for m in history)
        diagnostic["in_adapter_char_range"] += (
            C.sources.AGENT_CONTEXT_CHARACTERS[0] <= chars <= C.sources.AGENT_CONTEXT_CHARACTERS[1]
        )
        diagnostic["two_or_more_actions"] += len(history) >= 5
        diagnostic["rows"] += 1
        history_hash.update(C.A.canonical_json(raw))
        for mode, cap in (("plain", 768), ("thinking", 2048)):
            r = raw | dict(thinking=mode == "thinking", output_cap=cap)
            r["prompt_sha256"] = C.protection.canonical_identity(
                {k: r[k] for k in ("messages", "tools", "thinking", "convention")}
            )
            assert r["messages"] == x["conversations"][:-1] and not r["tools"]
            rendered = tok.render(history, [], reasoning_effort=prompts.reasoning_effort_for_row(r))
            n = len(tok.tokenize(rendered))
            totals[mode].append(n)
            fit = not prompts.too_long(r | {"input_tokens": n}, SPEC)
            diagnostic[mode + "_fits"] += fit
            diagnostic[mode + "_fits_two_actions"] += fit and len(history) >= 5
            diagnostic[mode + "_fits_adapter_chars"] += (
                fit
                and C.sources.AGENT_CONTEXT_CHARACTERS[0]
                <= chars
                <= C.sources.AGENT_CONTEXT_CHARACTERS[1]
            )
            pending.append((mode, r, fit))
    out["samples"][repo] = dict(revision=rev, rows_sha256=pin, rows=len(rows), **count)
C.status("tokenizer finished")
del tok
cal, guard = C.init()
C.status("guard loaded")
assert next(C.A.windows(witness, 16)) in guard.runs
assert set(C.hits(guard, prefix)) == {C.label(r) for r in protected}
guards = {mode: copy.copy(guard) for mode in ("plain", "thinking")}
for g in guards.values():
    g.seen = guard.seen.copy()
for mode, r, fit in pending:
    flags, refs = guards[mode].check(r)
    diagnostic.update(mode + "_" + flag for flag in flags)
    assert {"policy", "word_span"} <= set(flags)
    assert any(ref.startswith("cal:") for ref in refs)
    diagnostic[mode + "_calibration_hit"] += 1
    diagnostic[mode + "_six_terminal_calibrations"] += {C.label(v) for v in protected} <= set(refs)
    diagnostic[mode + "_fit_and_guard_pass"] += fit and not flags
out["v1"] = dict(
    counts=diagnostic,
    history_digest=history_hash.hexdigest(),
    range_tokens={k: [min(v), max(v)] for k, v in totals.items()},
)
path = D / "evidence.json"
if path.exists():
    assert json.loads(path.read_bytes()) == out
else:
    with path.open("x") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
print(out)
print("peak MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
