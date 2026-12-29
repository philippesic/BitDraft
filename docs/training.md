# Setup, Data and Training

## Setup

Requires Linux x86-64, Python 3.11.15 and `uv`. BitDraft uses a **single unified Python environment** (`.venv`) containing both check tools and numerical dependencies (`torch`, `gguf`, `numpy`, `pyarrow`):

```sh
uv sync --locked --group check --extra numerical --no-build
git config core.hooksPath .githooks
```

Invoke CLI commands via `.venv/bin/python -m bitdraft <command>` (or after `source .venv/bin/activate`). Model weights, datasets, compiled runtimes and run outputs live under gitignored `artifacts/`.

## Contamination guards and quotas

Every prompt has one role: `train`, `dev`, `confirmation`, or `heldout`. `heldout24` and its aliases never enter training, calibration, shortlist ranking, or selection. [protection.py](../bitdraft/data/protection.py) enforces split separation across prompt IDs, repository aliases, tool-bundle schemas/functions, 13-token code shingles, and credential/contact patterns (with the system-only `openhands@all-hands.dev` exception). Identity-field guards reject exact, mixed-case, NFKC, and embedded `heldout24` aliases consistently across selection, writing, capture, replay, fusion, dataset loading, DEV diagnostics, shortlist building, and comparisons without filtering free prompt text.

Retrain bank selection (`python -m bitdraft select-retrain SPEC OUT`) draws only from the 15 audited permissive sources in [retrain-sources-v1.json](../bitdraft/data/retrain-sources-v1.json) and rejects missing quotas, duplicate keys, or cross-role collisions. Unique supervised positions are keyed by `(record_id, logit_position)`.

Direct capture checks the bank's bound protection and supplied exclusions.
A relocated subset can use the original protection file by matching digest.
Training and shortlist ranking combine mixture and component exclusions,
check tokenized prompt hashes and refuse repeated prompts. Fusion carries
the mixture exclusions forward. Keep DEV-only exclusions separate from
the identities disallowed for every role.

## Screened NVFP4 inputs

Use the [versioned bank and qualification commands](../results/local-qualification/dataset-review.md)
for the December screening fixture. The pre-audit protection set is revoked
for TRAIN. The original evidence remains available for historical checks.
Keep the independent manifest hash. Each screened row binds the teacher,
prompt, group, aliases, source provenance, exclusion digest and purpose.
Keep the writer output tree intact, including shard receipts and its saved
specification. Screened inputs require writer replay. Direct capture and
mixing screened and legacy rows in the same selection are rejected.

For a calibrated screened fit set `calibration_corpus` to the separate
pinned TRAIN reserve. The two corpora must protect each other's identities
and match the teacher and FC. Calibration rows cannot enter a fit or
shortlist. With `min_labels: 3` and tails off, `matched_anchors` on each
fit record restricts both training and ranking to the ordered admissible
subset. Freeze four slots, the three-label ranking policy and logical
group count for the matched comparison.

## BitDraft 1.3 isolation

The [fourth screening inventory](../results/local-qualification/isolation.md#december-28-generated-answers)
has local replay clearance for 293 shards. The historical 52-case suite
DEV panel remains quarantined. Production data needs a separate audit.
Do not proceed from the older staging instructions to generation or fitting
without clearance. Keep private inputs and the active inventory together in
one checkout. All paths below use the project Python with the locked numerical
extra. This check is offline and needs no model inference.

1. Build the reference once with `python -m bitdraft freeze-isolation ARTIFACTS SNAPSHOT.jsonl`.
   This needs the pinned private December artifact layout with the prepared
   suite under `suite13/`, the three GGUF vocabularies and retained inputs.
   The snapshot has a fixed digest. Keep it private. A new reference requires
   a reviewed pin change. Retain existing rosters intact.
2. For NVFP4 `select-retrain`, include both `split-audit-1227/train-exclusions.json`
   and `suite13/exclusions.json` alongside existing exclusions and all four
   prior [text inputs](../bitdraft/data/isolation.py) plus `suite13/texts.jsonl`.
   This produces proposed `train.jsonl` with fit screens and a separate
   `dev.jsonl` when applicable. Reserve calibration before admission with
   separate mutual protections and `screen_row(..., "calibration")`.
3. Build a JSON spec with `schema` equal to `isolation-1.3-v1`, one `snapshot`
   pin and four lists of pins. Use `file_ref(path, spec.parent)` for each.
   Include every screened fit, ranking and calibration bank in `banks`,
   DEV-only banks in `dev`, benchmark task manifests in `workloads` and
   writer shards in `streams`. Keep unused lists empty. Start with prompts.
   Include all previously activated inputs, even after retiring a workload.
   For the [24 reused public tasks](../results/local-qualification/overnight-isolation.md),
   use `isolation-1.3-v2` with an additional `gate_links` pin. The review
   must bind `gate_links_sha256` and set `gate_links_review` to `clear`
   after verifying the frozen source, group and rendered tokens.
   For NVFP4 DEV reuse, include the exact DEV bank and each comparison
   workload. V2 records `frozen_dev_links` for rows matching the frozen
   prompt, tokens and provenance with only the NVFP4 template digest and
   verified protection ledger rebound. General and agentic tasks at caps
   128 and 512 must match the corresponding bank row and its digest.
   Suite matches remain blocked. The audit still checks every linked view
   against training inputs and generated streams.
4. Run `python -m bitdraft audit-isolation SPEC OUT` in a new directory.
   Exit 2 with a report means quarantine pending review. Invalid inputs fail.
   The report contains counts and one-based ordinals per role in file order.
   Zero denotes a protected set. Within each finding, look up the TRAIN view
   and the listed benchmark rows privately. Never inspect protected outcomes.
5. An independent offline reviewer checks the full inventory for shared
   tasks, translations, rewritten answers and paraphrases, including cases
   missed by retrieval. Record a nonempty `reviewer`, `report_sha256`,
   `semantic_review` equal to `clear` only if justified, and `false_positives`
   mapping one-based finding numbers (strings) to reasons covering every
   listed pair. Use an empty object if none. Identity matches cannot be waived.
   An unresolved historical match to an existing suite part blocks that
   entire part. Other unresolved matches block activation. Revise proposed
   inputs before scoring. Never trim a benchmark after scoring.
6. Rerun into a fresh directory with `--review REVIEW.json --activate`.
   This publishes a pinned receipt under `artifacts/isolation13/current.json`.
   Later activation checks for lost inputs under an exclusive lock.
   With separate authorization, write approved prompts, add the authenticated
   shards and repeat the audit and review **before replay**. Repeat for every
   new benchmark. Keep writer specs, receipts and original capture files.

The active inventory is a local trust anchor. Preserve its digest with run
provenance. Never reset it to admit a subset or use independent checkout
inventories for the same qualification. Explicitly inventory any external
model ancestry. Checks cover the declared files and maintained paths. They
cannot recover missing records, infer undocumented aliases, detect arbitrary
relabeling as an older target or establish the training history of an imported
GGUF. Historical unprofiled Q4 workflows retain their existing checks.

## Data pipeline

1. **Curate bank**: `python -m bitdraft select-retrain SPEC OUT` → `bank.jsonl` + `protection.json`.
2. **Generate target answers**: `python -m bitdraft write-bank SPEC OUT` → `token-stream-bank-v1` shards (set `"concurrency": 1` and `"context_checkpoints": false` in `SPEC` for exact repeatability; see [F053](../results/fresh-bank/result.md)).
3. **Replay teacher features**: `python -m bitdraft replay-tokens SPEC OUT` (or `capture` for DEV 8-tap captures) via `native/capture.cpp`. Verify parity with `python -m bitdraft replay-agreement REF REPLAY`.
4. **Pre-fuse frozen FC**: `python -m bitdraft fuse CORPUS BASELINE OUT` streams 8-tap FP16 features through Baseline's `fc.weight` into `fused.f16` (8× smaller).

### Writer qualification

Keep the single-slot target as the reference. Multi-slot runs with
`unified_cache=false` explicitly request continuous batching and separate
KV caches. Record the runtime build and use the same `BITDRAFT_*` settings
on resume. For experimental greedy-only slices, supply a pinned `drafter`
file reference and optionally `shortlist`, `depth` (default 3) and
`speculation` (default `draft-dflash`). Decode consistency is required.
Proposal and acceptance totals include resumed shards. Session speed
covers only the current invocation.

For exact concurrent NVFP4 runs use separate KV with
`BITDRAFT_PREFILL=1 BITDRAFT_VECTOR=1` on the qualified runtime. Reserve
at least `slot_context × concurrency` server tokens for separate KV.
Preserve the first server logs and each retry in `server/attempt-N/`.
The writer rebuilds a missing final result without restarting the server
when all expected shards and receipts verify.

For writer streams, `replay-tokens` reports `writer_agreement` in its result.
Check greedy tokens and stops against the reference and replay. Sampled
differences from greedy labels are expected. Check seeded repeats separately.
Counts of windows with 15 and at least 3 labels measure training yield.
No writer speedup is qualified by the reporting code alone.

Set `"strict_greedy": true` on 1.3 replay specs for classified writer
streams. This rejects greedy answer or natural-stop mismatches before
recording the row, including on resume. Sampled differences are reported.
Historical specs default to reporting alone. Fused corpora still need
the raw capture metadata, stream shards, protection and receipts for
authentication. Preserve the complete run through qualification.

## Moving a staged run

Keep the original specifications, pinned inputs and outputs under one root.
Use `file_ref(path, spec.parent)` for each input, including the teacher,
runtime, ordered stream shards, training manifests and resume checkpoint.
Resolve saved references against the directory of the file containing them.
For example, a writer shard points to `../protection.json` and a corpus row
points into its attempt directory. Use the original specification to resume.
The copy in the output directory records the original request.

Move the whole tree without changing its internal layout. Keep the original
fused bytes. [CPU and CUDA fusion](../results/local-qualification/portable-smoke.md)
can round differently. Commands return
absolute output paths for immediate use. The saved bank, writer, capture,
replay, fusion and training results use paths relative to their own directory.
Rebase a saved pin for a new spec with
`rebase_ref(pin, spec.parent, source=result.parent)`. Command logs retain
the execution paths. Legacy absolute references still require their original
locations. Rewriting a manifest changes its digest and invalidates exact resume.

## Training configuration and supervision

Training runs take a JSON config parsed by [TrainConfig](../bitdraft/config.py): model paths (`source`, `baseline`, `vocabulary`), `corpus` (`corpus-v1`, `fused-corpus-v1`, `corpus-mixture-v1`, `fused-mixture-v1`, or `fused-replay-min3-v1`), `mode` (`fresh`, `resume`, `continue`, `branch`), `slots` (default 4), `min_labels` (`15` for `full15`, `3` for 3-label admission, or `allow_tails: true`), `grouping` (`max_windows`, `activation_bytes`, `device_bytes`, optional `logical_windows`), `optimization` (AdamW group step sizes, cosine/constant schedule, `latent_scale`), `features`, optional `calibration`, and optional `plain: true` for the 4-bit control.

Supervision (`capture_supervision`) builds greedy chains stopping at the first disagreement or end-of-generation token (`logit[p]` predicts `token[p + 1]`). Each optimizer step processes one sequence group bounded by `Grouping.windows()` (with multi-piece gradient accumulation when `logical_windows` exceeds the physical memory limit) and chunks the vocabulary head in 128-row slices.

### Binary update modes

Set `binary_update` in the training JSON. The default `reference` keeps the
original arithmetic and checkpoint recipe. Choose `guarded` for speed or
`recompute` to recover memory by regenerating signs during backward. Both
require bounded F32 binary masters. Keep the same mode for exact resume.

The accelerated modes check the master bounds on entry and restore, track
changes between updates and check cache and quantizer validity before Adam.
Use one training thread with autocast off and IEEE F32 matmul. Only the
integer-valued forward dot temporarily enables CUDA TF32. Its result must
fit the exact F32 integer range. Inspect `binary_counts` for actual use.

For fresh CUDA calibration these modes evaluate the same clip grid on device
in bounded batches. Check `bound_search` and compare `values_sha256` with
the reference for a new workload. Grouping rows can change reduction order.

## Module owners and limits

- `bitdraft.train.trainer` owns single-process training, atomic checkpoints (keep-last-K), `metrics.jsonl`, `Telemetry`, and final GGUF export (`python -m bitdraft train CONFIG [OUT]`; fixed DEV eval via `eval-dev`).
- `bitdraft.model.calibration` owns the deterministic TRAIN activation calibration pass (+7.4 pts, F032 in `archive/pre-cleanup`).
- `bitdraft.model.shortlist` owns TRAIN-only frequency shortlists (`python -m bitdraft shortlist EXPORT CORPUS OUT`).
- `bitdraft.wsp` owns WSP quantization, polish (`wsp-polish`), export (`wsp-export`), and verification (`wsp-verify`).
- Long GPU jobs on the 5080 host are serialized through `pueue` group `gpu` via `jobwatch`.
- Portable tests in `tests/numerical/` use reduced CPU geometry and do not certify RTX 5080 throughput, memory headroom, or native CUDA kernel parity; qualify full-size changes on GPU with `GGML_CUDA_DECODE_CONSISTENT=32` and the native runtime.

## Exact resume

Preserve the ordered corpus manifest and the original recipe, including the
schedule endpoint. Set `mode` to `resume`, `parent` to the saved checkpoint and
`updates` to the desired cumulative total. Use `continue` for a new corpus.

If SIGTERM or SIGINT stops training before its update budget, the CLI
saves a checkpoint, records `interrupted` and `signal-stop` in
`result.json`, skips final export and exits 75. Resume from the recorded
checkpoint. Verify the requested update count and `budget-reached` before
advancing a shard. An abrupt host loss can leave only an earlier backup.

The training command checks supplied SHA-256 pins for the model inputs,
top-level corpus, parent checkpoint, quantizer, DEV spec, component manifests,
capture metadata and feature bytes as it reads them. A failed prefetch
propagates when consumed. Use hashed file references for reproducible runs.
Bare paths carry no content guarantee.

Current checkpoints bind the component manifests, effective sampling and
window policy, and loaded model inputs. Earlier checkpoints establish only
the dataset identity stored in their clocks. Both `resume` and `continue`
check a current checkpoint's cursor, Adam parameter groups, steps and moments,
tied weights and RNG state layout before copying weights. Only `resume`
requires the same dataset and recipe. Preserve and
verify a separate checkpoint digest to catch other byte changes.
