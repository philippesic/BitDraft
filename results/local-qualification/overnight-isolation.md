# Frozen-gate evaluation linkage for BitDraft 1.3 v2

2026-12-28. **Quarantined pending independent review.** Implementing Philip's
December 28 approval, `isolation-1.3-v2` adds narrow, independently auditable
linkage allowing evaluation-only imports to reference exact frozen
`release-gate-v1` `long-input` confirmation tasks already present in the
unchanged v1 snapshot (`ac0075b9…`). Original `isolation-1.3-v1` behavior,
snapshot hash, `suite13` v1, and all TRAIN, calibration, shortlist, DEV,
historical and lexical checks remain unchanged. No review was approved, no
inventory was activated, no GPU job ran, and no protected outcomes were read.

## Policy and proof contract

- **Original v1 preserved:** `isolation-1.3-v1` specs reject any `gate_links`
  key and emit the exact same `reserved/0` hard findings on the 24 long imports
  without consulting frozen gate links.
- **Explicit linkage manifest (`isolation-gate-links-v1`):** an
  `isolation-1.3-v2` spec pins a separate `gate_links` file alongside the
  unchanged v1 snapshot. Each link binds 19 explicit fields: `workload_sha256`,
  `import_id`, `import_group`, `import_role`, `import_scenario`,
  `import_token_sha256`, `import_record_sha256`, `gate_workload` (`long-input`),
  `gate_workload_sha256` (`6395641e…`), `gate_id`, `gate_group`, `gate_role`
  (`confirmation`), `gate_scenario` (`long-input`), `gate_source`
  (`speed-bench-throughput`), `gate_source_key`, `gate_role_origin`
  (`release-gate-v1`), `gate_prior_use` (`public-benchmark`),
  `gate_record_sha256` and `content_sha256`.
- **Fail-closed verification:** [isolation.py](../../bitdraft/data/isolation.py)
  resolves each `gate_record_sha256` exclusively against `role == "gate"` rows
  in the pinned snapshot, restricts imports to `public`, verifies exact equality of
  `messages`, `tools`, `thinking`, `output_cap`, ancestry (except `token_sha256`),
  scenario, category and allowed top-level keys, and rejects duplicates,
  dangling links or unknown hashes.
- **No reserved or training bypass:** TRAIN `banks` (`fit`, `calibration`),
  writer `streams`, `files["dev"]`, `select-retrain` and shortlist checks never
  consult `gate_links`. For a verified link, only keys proven to originate from
  the matched frozen gate record are accounted for in `excluded`: any residual
  key in `(row_keys & excluded) - gate_keys`, any overlap with `suite` or
  `suite-*` snapshot contents, and any `heldout24` key still emits an unwaivable
  hard `reserved/0` finding. Every linked row still enters `index`, `reverse`
  and `imports` so TRAIN, `prior-stream`, `prior-bank` and `review` checks run
  identically.
- **Independent review gate:** reviewing a v2 report requires explicit
  `gate_links_review == "clear"` and matching `gate_links_sha256` in addition
  to `semantic_review == "clear"`, `report_sha256` and adjudication of every
  non-identity finding. Active v2 receipts pin `gate_links` in both
  `receipt.json` and `current.json` and reject dropping active links on update.

## Real CPU quarantine audit

Using the read-only artifact tree and the pinned December review banks
(`control`, `calibration`, `swaps`) plus the 86-task pending
[v2 candidate workload](suite13-candidate.md),
[isolation13.py](../../bitdraft/eval/isolation13.py) built the 24-link manifest
deterministically (12 `8k` and 12 `16k` tasks) and `audit-isolation` ran both
`v1` and `v2` offline on CPU. Both exited `2` (`quarantined`).

| Metric | `isolation-1.3-v1` | `isolation-1.3-v2` | Delta |
| --- | ---: | ---: | ---: |
| Snapshot SHA-256 | `ac0075b9…` | `ac0075b9…` | Identical |
| Linked frozen gate tasks | n/a | 24 (0 residual hits) | +24 verified |
| Hard groups total | 27 | 3 | −24 `reserved/0` |
| Hard groups on `import-public` | 24 | 0 | −24 `reserved/0` |
| Hard groups on `suite-dev` | 3 | 3 | Unchanged |
| Finding groups total | 7,658 | 7,634 | −24 `reserved/0` |
| Candidate pairs total | 111,509 | 111,485 | −24 `reserved/0` |
| Flagged `import-public` rows | 54 | 33 | 3 long `[22, 25, 85]` + 30 agentic |
| Flagged `dev` / `gate` / `protected` | 329 / 118 / 26 | 329 / 118 / 26 | Unchanged |
| Flagged `suite-dev` / `public` / `ref` | 14 / 34 / 67 | 14 / 34 / 67 | Unchanged |

All 7,634 non-`reserved/0` findings and all non-`reserved` training flags in
`audit-v2/report.json` matched `audit-v1/report.json` identically. Two
independent builds of `gate-links.json` and two independent runs of
`audit-isolation` on `plan-v2.json` matched byte for byte. No active receipt
was written (`artifacts/isolation13/current.json` absent).

The parent reconstructed source groups from both resolved parquet files,
rendered and tokenized each task with the pinned native NVFP4 tokenizer,
and independently reproduced all 24 record hashes and the link manifest.
Each linked workload must contain this exact set. The canonical hash of
the sorted import record hashes is
`8279a2317dc5ac35eca14d760a145bfd89f957fe23f1136764b42b7b2208c972`.
This covers the group and token digest even when the link file is rebuilt.

## Reproduce on CPU

```sh
umask 077
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
A=/home/philip/BitDraft/artifacts
D=$(mktemp -d)
.venv/bin/python -m bitdraft freeze-isolation "$A" "$D/ref2.jsonl"
.venv/bin/python - "$A" "$D" <<'PY'
from pathlib import Path
import sys
from bitdraft.eval.isolation13 import gate_links
from bitdraft.io import file_ref, write_json
a, d = map(Path, sys.argv[1:])
b = a / "dataset-review-1227/review"
wl = a / "suite13-428/workloads.json"
gate_links(a, [wl], d / "gate-links.json")
write_json(d / "plan-v2.json", dict(
    schema="isolation-1.3-v2",
    snapshot=file_ref(d / "ref2.jsonl", d),
    gate_links=file_ref(d / "gate-links.json", d),
    banks=[file_ref(b / k / "train.jsonl") for k in ("control", "calibration", "swaps")],
    dev=[], workloads=[file_ref(wl)], streams=[]))
PY
.venv/bin/python -m bitdraft audit-isolation "$D/plan-v2.json" "$D/audit-v2"
```

Expect exit `2` (`quarantined`, `hard: 3`, `linked_gate_tasks: 24`).

## Remaining blockers

- Independent review is still required for the lexical hits on long rows `[22, 25, 85]`, all 30 OpenHands additions and
  the existing bank findings before any activation.
- All 32 intervening NVFP4 follow-up histories remain missing; after separate
  compute authorization and assembly, both `pending` and `assembled`
  `workloads.json` files must be linked and audited together before v2
  measurements.
- The three historical `suite-dev` hard links remain unresolved; keep
  `suite-dev` out of selection.

## Artifact disposition

Private quarantine audit outputs live under
`/home/philip/BitDraft/artifacts/overnight-1228/isolation/` (`0700`/`0600`).
Main artifact trees (`suite13`, `suite13-428`, `update-gate`,
`dataset-review-1227`, `split-audit-1227`, historical streams and banks) were
read-only and unchanged. Retain this directory through independent review:

- `ref2.jsonl`: `ac0075b9a8d571b9de30cc7a146960de20459e7264a044b92c3a83e02705452f`
- `gate-links.json` (and repeat `gate-links-check.json`): `65f9bac44a4a14053e904964fe7aae30b5e3c9db393dce732375aa435bfc43a1`
- `audit-v1/report.json`: `36885fddb4c8e104b798ee11f33b1f174e750b68162562943954dfaca87d2ca4`
- `audit-v2/report.json` (and repeat `audit-v2-repeat/report.json`): `9183eeadfd9c84d0f77f589269f856f7f3413314aa736d14c396efd8248aa159`
