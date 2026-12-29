# Do interrupted local serving, generation and training workflows recover cleanly on the RTX 5080?

2026-12-29. Yes for local POSIX backup and restore into a fresh working
directory on this host. After integrating the independently reviewed
`alias-v3` (15 files) and `checkpoint-v3` (4 files) safety guards, all
three RTX 5080 recovery rehearsals passed with exact byte/token/tensor
parity and zero leaked processes:

| Drill (job) | Scope | Cut point | Verified recovery outcome |
| --- | --- | --- | --- |
| `native-recovery-1229-dev` (1080, 2m35s) | NVFP4 B1 DEV panel (27 tasks × 3 arms = 81 rows) | Interrupted at 57 measured rows (mid-second drafter) | Killed server reaped with SIGKILL; restored into fresh dir, skipped completed clean step, restarted interrupted panel cleanly; all 81 rows, tokens (3,237/arm), stops, draft counts and verification rounds (1,808 / 1,782) matched reference and historical receipt |
| `native-recovery-1229-writer` (1081, 30s) | NVFP4 B8 TRAIN writer (2 × 8-row shards, 10 greedy + 6 sampled) | Interrupted after atomic shard 0 (8 rows, 4,096 tokens) | Restored shard 0 byte-identically, resumed only shard 1 on fresh server (`attempt-1`), recovered all 16 rows / 7,778 tokens matching authenticated canonical payloads |
| `recovery-fixed-1229` (1082, 9s) | Live integrated W1_M training + ops backup/restore on 5080 | Interrupted after final update-12 checkpoint before export/result | Deferred incomplete update-12 publication, preserved valid update-8 pointer, restored into fresh directory with rebound source and completed updates 9–12; matched fresh 12-update control across all 80 tensors (parameters, Adam moments, CPU/CUDA RNG) and all 463,840 GGUF bytes (`ea347412…`) |

## Safety guards integrated

Two reviewed fixes (`artifacts/foundation-1228/morning/guards-review-v3/REVIEW.md`)
were applied to the repository after all pinned scoring and runtime runs
finished:

1. **Alias and provenance guard (`alias-v3`, 15 files).** Extends
   `heldout24` alias checks to `project`, `question_id` and `src_id`
   (including nested ancestry/source rows), shares source admission
   across replay, fit, calibration and shortlist, and enforces writer
   projection digests on screened shard maps.
2. **Checkpoint publication guard (`checkpoint-v3`, 4 files).** Refuses
   to rotate backup pointers onto unreceipted final checkpoints,
   incomplete staged inputs or empty command receipts, tracks true
   highest checkpoint progress when the runner pin lags, and preserves
   the last resumable generation on failure.

Re-auditing the live v4 inventory against the integrated checkout
verified every component: `guard-replay-1229` (job 1083) ran
`bitdraft audit-isolation` and reproduced the approved isolation
`report.json` (`a459c9fc…`, `620,764` pairs, `18,547` groups, `3` hard
hits quarantined to `suite-dev`, `24` linked gate tasks) byte for byte
before exiting 2 on a wrapper expectation for a separate `summary.json`
file (`audit-isolation` prints summary JSON to stdout). Follow-up live
runs of `alias-check/rescan.py` (`2,321` bank/source/source_row entries,
`184` short DEV families, zero hits), `loss_budget.py` and
`provenance-audit.py` against the integrated checkout then matched the
pinned `loss-budget.log` and `provenance-0229.log` references byte for
byte (`guard-qualified-{inventory,corpus,provenance}.log`).

## Scope and limits

These drills verify local process interruption, death-pact reaping,
backup pointer integrity, fresh-directory restore and exact RTX 5080
continuation on one POSIX filesystem. Cross-GPU continuation, machine
loss, off-host cloud object storage and full-scale 100K-capture QAT
recovery remain untested and require a separate cloud rehearsal before
production QAT.

## Artifact disposition

Philip retains `artifacts/foundation-1228/morning/native-recovery/`
(`gpu-dev/`, `gpu-writer/`), `artifacts/foundation-1228/morning/recovery-fixed/`
(`gpu/receipt.json` for the 80-tensor GPU pass; `audit.json` is the
separate 79-tensor CPU audit), `artifacts/foundation-1228/morning/alias-v3/`,
`artifacts/foundation-1228/morning/checkpoint-v3/`,
`artifacts/foundation-1228/morning/guards-review-v3/`,
`artifacts/foundation-1228/morning/guard-replay.log`,
`artifacts/foundation-1228/morning/guard-qualified-actual/`,
`artifacts/foundation-1228/morning/guard-qualified-{inventory,corpus,provenance}.log`
and `artifacts/foundation-1228/morning/guard-qualified-receipts.sha256`
through the 1.3 decision.
