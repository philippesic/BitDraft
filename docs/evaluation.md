# Native runtime and evaluation

## Runtime and helpers

Build the BitDraft `llama.cpp` fork (currently `bitdraft-runtime-v13` / local `v14`) with CUDA enabled, then register the build and compile the four C++ helpers in `native/`:

```sh
python -m bitdraft local-runtime CHECKOUT BUILD_DIR OUT
python -m bitdraft build-helpers RUNTIME_DIR OUT
```

[server.py](../bitdraft/runtime/server.py) launches `llama-server` via [child.py](../bitdraft/runtime/child.py) (`PR_SET_PDEATHSIG` death pact) with `GGML_CUDA_DECODE_CONSISTENT=32` and `--cache-ram 0` by default.

Use a single serving slot and normal context checkpoints for local v14
comparisons. The row cache and unpack corrections live in a separate
local build. Multiple slots can still change greedy outputs. Preserve
the exact runtime inventory alongside each result. See the
[runtime screen](../results/runtime-screen/result.md). The separate
[multi-slot candidate](../results/local-qualification/batch-fix.md)
isolates prompt processing, separates KV streams and keeps vector
attention for small verification batches. Its greedy tests used the
single-slot target as an external reference. Always check both concurrent
arms against that reference, since both can agree and still drift from B1.
Compare proposed and accepted counts per request against the same drafter
at B1 as well. On the [NVFP4 development panel](../results/local-qualification/nvfp4-baselines.md),
stock DFlash matched target text even as its B8 acceptance fell from
55.96% to 16.28% on identical inputs. Exclude affected timings.
The [stock sampler fix and regression](../results/local-qualification/stock-sampling.md)
preserve separate GPU result storage when a different slot becomes active.
This additional patch is local to the concurrency candidate.

## Comparisons

Run paired multi-arm evaluations with:

```sh
python -m bitdraft compare SPEC OUT
python -m bitdraft live SPEC OUT
python -m bitdraft calibrate-depth SPEC OUT
```

Match target precision, tokenizer/template, exact prompts and output caps, generation policy, runtime, draft depth, KV type, and data role across arms. Complete-request throughput is always total emitted tokens divided by total HTTP request wall seconds; acceptance is total accepted drafts divided by total proposed drafts (excluding target correction/bonus tokens).

Greedy speculative arms must match target-only token IDs, text, and stop reasons on every request (standalone check: `python -m bitdraft verify-greedy SPEC OUT`). Sampled runs (temperature 0.7, top-p 0.9, 3 seeds) are qualified with `python -m bitdraft verify-sampler SPEC OUT` and paired by `(request, seed)`.

Use the CUDA verifier's full `result.json` as the sampling qualification
for a CUDA comparison. The runner checks the target and runtime hashes,
process exit, EOS tokens and all four native distribution cases for each
of sample-and-match and rejection. Qualified results record the receipt's
SHA-256. DEV pilots can omit qualification by setting it to `null`. Their
timings do not qualify a throughput claim.

The comparison runner verifies pinned inputs before execution and again
before accepting a result. Retain original fit or release digests when
building a new specification. A freshly computed hash alone can record
a bad cached copy as a new reference. See [F057](../results/binary-rehearsal/result.md#input-integrity).

### BitDraft 1.3 target

Set `"target_profile": "bitdraft-1.3-nvfp4"` in a comparison specification
to require the November Qwen3.5-4B NVFP4 file
(`5447bdb8596601fa20f41e849da0a15fca7da389d3ffdab6d0aeb64634064fa5`).
The profile checks the target pin, disables built-in MTP and checks the
server's mapped runtime libraries. It records the profile and target hash
in results. Use a separate unprofiled comparison for Q4_K_M transfer.
The 1.3 profile is unavailable to the frozen v1 release gate.

For sampled qualification, include the runtime's GGML, llama and
llama-common libraries loaded by the verifier in the sampler specification.
Fresh receipts bind their names and digests and the verifier binary hash.
The 1.3 profile requires matching library evidence. Older receipts without
that evidence remain specific to the unprofiled workflow.

### Measurement checks

The runner checks tokenized prompts across arms, repeats and seeds. Each
completion must finish without truncation, match its declared input and
output counts, and report valid timings. Uncached requests must process
the entire prompt. The speculative server log must reconcile with every
HTTP response, including warmups. Only measured requests enter totals.
The standalone verdict repeats the log check. Retain the full session
directories, including warmup requests, responses and logs.

Use `verification_rounds` and `accepted_per_verification_round` for native
verification calls. The older `derived_rounds` and associated per-round
ratios estimate decoding steps from emitted tokens minus accepted drafts
minus requests. Fallback steps and stops inside a verified block can
separate the two counts. See the [CPU audit](../results/local-qualification/metrics.md).
Exact depth calibration checks every cost and survival output against
the target at the same prompt and effective output cap. Missing pairs
run in a separate target-only session under `survival-target/`. Its
timings stay outside the depth cost estimates.

## Selection

[stats.py](../bitdraft/eval/stats.py) computes stratified paired source-group bootstrap 95% intervals (keeping repeats and seeds within each source group together). A development candidate improves on a control only when the paired lower bound clears parity without regressing specialist or agentic completion strata. Keep general, thinking, sampled, long-context, tool-call, and agentic-coding results separate rather than pooling them.

## Public release gate

The frozen release gate definition lives at [release-gate-v1.json](../bitdraft/eval/release-gate-v1.json) with its pinned SHA-256 roster in [gate.py](../bitdraft/eval/gate.py):

```sh
python -m bitdraft prepare-gate SPEC OUT
python -m bitdraft gate-verdict SPEC OUT
```

`prepare-gate` produces category-balanced v2 general splits (880 prompts across two reversed-order halves) plus thinking (320), sampled (242 × 3), long input (180), agentic replay (60), tool calls (120), and unseen ReAct tool format (120). `gate-verdict` checks full roster coverage, exact row/response receipts, stock & 4-bit control bounds, and opposite-order session drift.

The target, candidate, stock and trained control must have distinct file
hashes. Both drift arms repeat the stock model and serving policy. Their
tokenized prompts and greedy outputs must match the corresponding general
split, including the target's stop reason.

## Compact BitDraft 1.3 NVFP4 suite

The [342-case diagnostic](../results/local-qualification/suite13.md) remains quarantined.
The separate [428-case candidate](../results/local-qualification/suite13-candidate.md)
adds 32 follow-ups, 24 long and 30 agentic cases. Prepare on CPU with
`suite13 candidate ARTIFACTS NEW_DIR`. The [v2 runner](../results/local-qualification/suite13-candidate.md#v2-execution-after-clearance)
requires clearance before histories and fresh review before measurements. The original suite follows.

Philip approved a separate evaluation protocol on December 27, 2026. Gate v1
above and its historical results retain their original meaning. The
[input pins](../bitdraft/eval/suite13-inputs.json) and
[roster](../bitdraft/eval/suite13-roster.json) define this measurement.
Freeze the candidate and prior file hashes before running. Never rank models,
select checkpoints, tune or train on these responses. No release pass rule
has been adopted for this suite.

| Workload | Public | Independent reference | Cap | Sampling |
| --- | ---: | ---: | ---: | --- |
| SPEED general | 110 | 176 | 1,024 | Greedy |
| SPEED thinking | 24 | 40 | 2,048 | Greedy |
| SPEED sampled | 66 | 132 | 1,024 | 0.7 temperature, 0.9 top-p |
| SPEED second turn | 16 | 32 | 512 | Greedy |
| SPEED long | 24 | 48 | 512 | Greedy |
| OpenHands replay | 30 | 60 | 512 | Greedy |
| BFCL native | 72 | 144 | 256 | Greedy |

General and sampled balance all 11 categories. Each sampled prompt runs
once, with two of each seed 9201–9203 per category on public inputs and
four each on reference. Top-k and min-p are zero. Thinking covers coding,
math, reasoning and STEM. Long crosses the 8K and 16K configurations with
low, mixed and high entropy. Actual tokenizer lengths vary. BFCL covers
simple, multiple, parallel, parallel_multiple, live_simple and live_multiple.
The separate 32-case concurrency panel runs synchronized waves at 1/2/4/8
slots, cap 256. Natural EOS throughout. No tools execute.

### Reconstruction and audit

Use the pinned local artifact tree and keep prompts, rendered tokens,
restricted source material and responses private. See the input manifest for
upstream repositories, revisions and SHA-256. The NVIDIA Model Optimizer
resolver at 3497c11ea16ff44109e8a2d581026cb1d5a7e828 restores masked turns in
parquet order (`artifacts/update-gate/REPLAY.md`). Reuse the verified v1 long
and agentic workloads and cuts; the 30 additional reference repositories use
the maintained SWE adapter and exclusion ledger. Full reconstruction also
requires the private historical bank and calibration receipts, native tokenizer
helper and [fixed local runtime](../results/local-qualification/stock-sampling.md#reproduction);
the suite checks their digests.

[Preparation](../bitdraft/eval/suite13_data.py) sorts by SHA-256 of canonical
JSON (`seed=1301227`, scenario, ID), reserves reviewed follow-ups first, then
fills fixed quotas. Frozen target answers use greedy seed 8101, cap 1,024 (cap
stops retained; no first-turn time enters follow-up throughput). Reject
duplicate source groups, repeated normalized user texts, near matches (12
shared 13-token shingles and 35% containment), known bank identities, invalid
tool shapes, repeated BFCL schemas, missing template data and overlength
inputs; SWE splits by repository. Review the audit before measuring and include
`exclusions.json` and `texts.jsonl` in future banks alongside existing
exclusions, gate texts and inherited calibration/ranking/heldout/DEV guards.
Missing archives and unrecognized forks limit what these checks can prove.

### Isolation before new measurements

Follow [1.3 isolation](training.md#bitdraft-13-isolation) first. New suite
measurements bind the active receipt at start and finish; repeat inherits
public quarantine. Earlier validation reports without this receipt remain
historical only; release reports require a receipt. Blocked parts stay visible
as missing coverage; do not replace individual cases. Register future schema-1
task files under `workloads` (explicit role, ID, group, messages, ancestry
with `source`, `source_key`, native `token_sha256`, plus split/aliases/tree/
branch/issue/repository/document/tool identities), `dev` for DEV-only banks,
and all fitting banks and authenticated answers. The fixed suite is already in
the snapshot; see [current coverage and quarantine](../results/local-qualification/isolation.md).

### Running

Use jobwatch on the 5080, with a new prepared directory and a new run
directory per comparison. Legacy `suite13` runs require the three fixed-slot
exports below; clean-env `suite13-v2 --runtime` runs strip ambient `BITDRAFT_*`
and bind `qualified_runtime_env` per regime (`single`, `batch_b1_draft` with
consistent FA/WSP at batch B1, `batch_target`, `batch_draft`) automatically.

```sh
set -eu
A=$PWD/artifacts; D=$A/suite13-reproduction; R=$D/validation
# Legacy suite13 (fixed-slot env required):
export BITDRAFT_PREFILL=1 BITDRAFT_VECTOR=1 BITDRAFT_BATCH_TRACE=0
suite13() { .venv/bin/python -u -m bitdraft suite13 "$1" "$A" "$D" "${@:2}"; }
suite13 prepare
for stage in dev batch public repeat reference report; do
  suite13 "$stage" --run "$R"
done
```

Preparation qualifies both native CUDA samplers and generates histories (a
CPU-only reconstruction can reuse saved `sampler/` and `histories/` in a
fresh directory). DEV runs 52 disjoint sources at 186 caps per arm; repeat
reverses arm and request order on one public prompt per scenario/category.
For a four-way release, pass `--release MODELS.json` (`prior` and `candidate`
with `path` and `sha256`, keeping target and stock fixed with four distinct
files) to only `batch`, `public` and `report` with a fresh run directory.

For clean-env `suite13-v2` five-model releases (no legacy `BITDRAFT_*`
exports), pass `--release MANIFEST.json` (`bitdraft-1.3-nvfp4-release-v2`) and
`--runtime runtime.json` to `batch`, `public` and `report` (rejected on v1 and
`histories`). It pins `runtime` (`manifest`, `inputs`, `source`, `server`,
`verifier`, `libraries`, `env`, `consistent=32`, `context=32768`, `depth=3`,
`shortlist_request_rows=2048`, `kv_type="f16"`, `speculation="draft-dflash"`)
and five distinct arms: `target` (`none`), `stock` (`dflash`),
`higher_precision` (`dflash`), `one_bit_competitor` (`dflash`/`w1m`/`wsp`) and
`bitdraft` (`w1m`/`wsp`). Trained arms require `mode="trained"`, NVFP4
`teacher_sha256`, shared `corpus_sha256`, distinct `training_run` IDs and no
parent link to another trained arm; external shortlists are forbidden with
embedded shortlists. Paths stay relative to artifacts. Preflight checks
3×n_layers FFN coverage, GGUF markers, shortlist alignment and v15 C++ summary
logs. `public` uses a 5×5 Latin square (`b1-g{0..4}-ARM`); `batch` uses
reversed 16-task halves (`b{1,2,4,8}-g{0,1}-ARM`). `report-v2.json` is
descriptive; B8 is exploratory. `suite13-v2 verdict` revalidates sealed
sessions, `code_sha256`, chronology, pinned trained-arm provenance
(`train_result`, `wsp_export`/`wsp_verify`, `isolation_receipt`) and an
approved policy JSON (`approved: true`).

Each finished session carries a seal; repeated stages recheck completed
sessions (preserve a failed attempt elsewhere before retrying). Reports recheck
roster, runtime, sampler, settings, raw requests, responses, native counters,
wall times and seals. Concurrent arms must match external target B1 and their
own B1 draft counts; aggregate concurrency throughput uses summed wave spans
(each wave must overlap) and percentiles use actual HTTP latencies.
Single-request speed includes prefill. Report scenarios separately; no semantic
correctness or task-success claim.

Private reports include category shares, source/subject/format counts, input
ranges, compression, acceptance and paired speed ratios/differences (10,000
paired source-group draws within category and seed; whole waves at concurrency),
conditioned on fixed strata and runtime. Replacement draws drive the p95 error
check (3 pts / 3% vs target on general, 5 pts / 5% elsewhere), testing 2× then
3× preordered reserves when deficient (descriptive only). DEV tail acceptance
uses counter differences only on exact prefixes; elapsed times are complete HTTP.
