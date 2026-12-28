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

Use the pinned local artifact tree. Keep all prompts, rendered tokens,
restricted source material and responses private. See the input manifest
for upstream repositories, revisions and SHA-256. The NVIDIA Model
Optimizer resolver at 3497c11ea16ff44109e8a2d581026cb1d5a7e828 restores
masked turns in original parquet order. The retained recipe lives in
`artifacts/update-gate/REPLAY.md`. Reuse the verified v1 long and agentic
workloads, including those exact cuts. The 30 additional reference
repositories use the maintained SWE adapter and the retained exclusion
ledger. Full reconstruction also requires the private historical bank and
calibration receipts, native tokenizer helper and [fixed local runtime](../results/local-qualification/stock-sampling.md#reproduction).
The suite checks their digests. An arbitrary rebuild cannot replace a pin.

[Preparation](../bitdraft/eval/suite13_data.py) sorts by SHA-256 of
canonical JSON containing seed 1301227 and the scenario and ID. It reserves
reviewed follow-ups first, then fills fixed quotas in order, skipping
ineligible records. Frozen target answers use greedy seed 8101, cap 1,024.
Cap stops are retained. No first-turn time enters follow-up throughput.
Reject duplicate source groups, repeated normalized user texts, near matches
(12 shared 13-token shingles and 35% containment), known bank identities,
invalid tool shapes, repeated BFCL function schemas, missing template data
and overlength inputs. SWE is split by repository to avoid template overlap.
A missing quota or a changed roster stops preparation. Review the generated
audit before measuring. For future banks include the generated
`exclusions.json` and `texts.jsonl` in addition to existing exclusions and
gate texts. Keep the inherited calibration, ranking, heldout and DEV guards.
Missing archives and unrecognized forks limit what these checks can prove.

### Isolation before new measurements

Follow [1.3 isolation](training.md#bitdraft-13-isolation) first. New suite
measurements bind the active receipt at start and finish. Repeat inherits
public quarantine. Earlier validation reports without this receipt remain
historical only. Release reports require a receipt. A blocked part must
remain visible as missing coverage. Do not replace individual cases.

Register future schema-1 task files under `workloads` before an NVFP4
comparison, including DEV, confirmation and concurrent panels. Give each
task an explicit role, ID, group, messages and ancestry with `source`,
`source_key` and native `token_sha256`. Preserve split, aliases, tree and
branch IDs, issue and repository, document and tool identities wherever
applicable. Use `dev` for DEV-only capture banks. The runner checks actual
workload bytes and native tokenization. Register all fitting banks and their
authenticated answers, including historical use of the model being tested.
The fixed suite is already in the snapshot. See the [current coverage and
quarantine](../results/local-qualification/isolation.md).

### Running

Use jobwatch on the 5080, with a new prepared directory and a new run
directory per comparison. Set the following inside each job. The example
assumes the qualified build and models at their pinned relative paths.

```sh
set -eu
export BITDRAFT_PREFILL=1 BITDRAFT_VECTOR=1 BITDRAFT_BATCH_TRACE=0
A=$PWD/artifacts
D=$A/suite13-reproduction
R=$D/validation
suite13() { .venv/bin/python -u -m bitdraft suite13 "$1" "$A" "$D" "${@:2}"; }
suite13 prepare
for stage in dev batch public repeat reference report; do
  suite13 "$stage" --run "$R"
done
```

Preparation qualifies both native CUDA samplers and generates the histories.
A CPU-only reconstruction can reuse the saved sampler and history session
directories under the same names in a fresh directory. The diagnostic DEV
stage uses 52 disjoint source prompts at 186 real caps per arm. Repeat
reverses arm and request order on one public prompt per scenario/category.
For a release, pass `--release MODELS.json` to only `batch`, `public` and
`report` with a fresh run directory. The object contains `prior` and
`candidate`, each with a file path relative to the artifact tree or absolute
and an independently supplied SHA-256 under keys `path` and `sha256`.
This keeps target and stock fixed. All four files must differ.

Each finished session carries a seal. A repeated stage rechecks completed
sessions. Preserve a failed, unsealed attempt elsewhere before retrying.
The report checks the roster, runtime, sampler, settings, raw requests,
responses, native counters, wall times and seals again. Every concurrent
arm must match external target B1 and its own B1 draft counts. Use summed
wave spans for aggregate concurrency throughput and actual HTTP latencies
for percentiles. Each wave must overlap. Single-request speed includes prefill.
Report scenarios separately. No semantic correctness or task-success claim.

The private report includes category prompt, token and time shares,
source/subject and format counts, input ranges and compression as a rough
repetition indicator. It reports acceptance and all paired speed ratios,
with 10,000 paired source-group draws within category and sampling seed.
Intervals condition on the fixed strata and runtime. Whole waves are the
paired unit at concurrency. The size study reports both replacement and
finite-population draws from the independent reference. Only the former
drive the 95th percentile absolute error check (3 points acceptance and
3% relative speed vs target on general, 5 points and 5% elsewhere).
When deficient, test double, then triple size where balanced reserves permit.
Use only preordered reference rows for these conditional extensions.
Their performance is descriptive since the reference informed the size.
DEV tail acceptance uses counter differences only where the shorter
completion is an exact token prefix. Cap-boundary effects may enter those
differences. All elapsed times come from complete HTTP requests.
