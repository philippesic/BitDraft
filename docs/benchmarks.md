# Benchmarks

The [v1.2 comparison](../results/wsp-release/result.md) measures the packed WSP model, original W1_M and controls on the same public target and runtime v13. Use its measurements for current release comparisons. The [batch study](../results/wsp-release/batch.json) uses separate DEV workloads.

Native runs measure acceptance/speed; loss/top1 diagnose learning. Routine training
checks execute only the candidate against saved target/baseline/leader records. The
complete pause must fit 120 seconds every 1800–3600 optimizer seconds; qualify the actual
pause before production. Request scores and whole application tasks stay separate.

```sh
uv run --locked --no-sync --offline python -m benchmarks COMMAND INPUT [OUTPUT]
```

Writing commands default to the matching folder under ignored `artifacts/` and reject
destinations outside it. [Storage](storage.md#new-output-locations) defines relative names,
explicit paths and the shared saved-reference registry.

| Commands | Purpose |
| --- | --- |
| `plan`, `verify-inputs` | Native comparison units/warmups; optional model/runtime hashing |
| `native-build`, `native-helpers` | Authenticated runtime/helper builds |
| `curate`, `admit-bank`, `select-supplement`, `select-expansion` | Role-safe prompt preparation/selection |
| `generate-sessions` | Target-only greedy TRAIN tool sessions for session captures |
| `plan-long-projects`, `prepare-long-projects` | Long-context TRAIN session tasks from full repository snapshots (CPU) |
| `prepare-project-workflows`, `prepare-replays`, `prepare-panels` | Project controls, measured histories, live/harness inputs |
| `capture`, `evaluate` | Teacher features; matched teacher-forced DEV loss |
| `replay-tokens`, `replay-agreement`, `write-batched` | Rebuild captures from stored token IDs, compare them, measure parallel writing ([data](data.md#token-streams-and-replay)) |
| `select-retrain`, `write-bank`, `staged-train` | Release retrain prompt bank, its batched answers, and shard-by-shard training ([data](data.md#retrain-bank)) |
| `prepare-gate` | Public release gate workloads, decontamination texts and exclusions ([release gate](#public-release-gate)) |
| `gate-verdict` | Pass/fail of the frozen release gate from gate comparison results ([release gate](#public-release-gate)) |
| `compare`, `live` | Isolated native requests; executing tool episodes |
| `campaign-preflight`, `campaign`, `campaign-report` | CPU admission; training; read-only health |
| `prepare-checks`, `record-reference` | Frozen lean cohorts; authenticated reusable references |
| `scenario-report` | Per-scenario paired comparisons and Level 2/3 decisions |
| `prepare-initialization` | Reusable authenticated model basis; no training or capture |
| `suite` | Broader panels and optional state selection |
| `verify-greedy`, `verify-sampler`, `profile-native` | Independent decisions, distributions, kernel activation |
| `reduce-trace` | Structural round accounting, not an independent verifier |
| `calibrate-depth` | Serving draft depth for one target, drafter, runtime and GPU |
| `build-table-quantizer`, `vocabulary-variants` | The runtime's own table quantizer; shortlist and lower-bit vocabulary variants of a W1_M export ([native vocabulary](#native-vocabulary-shortlist)) |

Execution commands freeze source and use [the numerical environment](development.md)
where needed. Preserve inputs, logs, ownership and failures. Comparison outputs must be
new; capture resumes verified records. Resume campaigns/suites with their recorded source
and specification. Checkout edits do not alter active runs. CPU preflight is not runtime
qualification. Run [local checks](development.md); there is no hosted CI.

## Three evaluation levels

Level 1 checks training progress: the unchanged 60-request candidate-only screen and
120 fixed teacher-forced DEV windows, plus separate 20-window agentic-history and
20-window thinking groups. Loss/top1 are diagnostics, not speed evidence. Preserve the
120-second complete training pause budget; a standalone diagnostic timing does not
qualify a production campaign interruption.

Level 2 guides development decisions. Run the four routine cohorts below, the fixed
12-request thinking slice, the same 12 sampled requests with two seeds, and the
12-task `agentic-coding` slice. Every primary scenario must be visible. If any slice
is worse than Baseline or the prior leader beyond its paired 95% interval, or its
speed direction disagrees with the broader request panel, Level 3 is required before
a decision. Saved timing is descriptive; acceptance regression against a saved leader
also triggers escalation. Historical speed direction still participates in the disagreement
check. The report lists unresolved timing when no paired interval exists; absence of an
escalation trigger is not speed qualification. Invalid outputs or an agentic completion
regression also block clearance. Missing scenarios or the broader-request comparison
prevent a Level 2 clearance. The broader panel and every primary scenario
must compare the candidate with Baseline and, when included, the same prior
leader. Check correctness for the candidate and controls, including target-only.

Level 3 is required to claim **faster**: all routine request coverage, all 40 thinking
requests, the same 40 sampled requests with three seeds, and the comprehensive
agentic-coding suite. For every primary scenario, the lower bound of the paired 95%
speed interval must exceed 1 against target-only and be at least 1 against Baseline.
Agentic coding decides: a request-panel gain cannot compensate for a workflow failure
or regression. Missing, invalid, sparse or inconclusive evidence cannot pass. A passed
DEV suite reports `confirmation-required`; the claim needs one successful run on
fresh, protected, source-disjoint confirmation data. Reused DEV is selection data.
heldout24 and its aliases remain the final reserve and are not consumed here.

Primary scenarios are `agentic-coding`, `coding-requests`, `chat-writing`, `reasoning`,
`long-documents`, `thinking-on`, and `sampled`. Structured/tool requests remain separately
reported as `structured-tools`; their regressions must also be inspected. Request/task
metadata may carry plain `scenario`, `project`, `style` and `task_kind` fields. An agentic project
uses `group: project:owner/repository` across its tasks and instruction styles, preserving project-level
uncertainty. Scenario tags do not manufacture independent observations.

## Evaluation contents and cadence

| Level | Panel | Units per candidate/target | Execution |
| --- | --- | ---: | --- |
| 1 | Teacher-forced diagnostics | Original 120 DEV windows + 20 agentic-history + 20 thinking | Separate metrics; no native speed claim |
| 1, 2, 3 | Training screen | 60 requests, 128-token caps | Candidate pass; saved controls |
| 1 | Training screen v2 (`screen-v2`) | 60 requests across the six request-visible release scenarios; 256-token thinking caps, 128 otherwise | Candidate pass; saved controls; supplementary |
| 2, 3 | Broader requests | 120 requests, existing longer caps | One pass; four ordinary primary scenarios plus structured/tools |
| 2, 3 | Prefix sensitivity | 6 groups × 3 prefixes = 18 requests | Supplementary sensitivity check |
| 2, 3 | Legacy live | 12 tasks, two per family | Supplementary application check; failures stay denominated |
| 2 | Thinking slice | 12 requests, thinking enabled, 2,048-token cap | One greedy pass |
| 2 | Sampled slice | Same 12 requests, thinking disabled × 2 seeds | Temperature 0.7; paired by request and seed |
| 2 | Agentic slice | 12 tasks, two per project | One greedy pass; [scope](#agentic-coding-panels) |
| 3 | Thinking suite | 40 requests, thinking enabled, 2,048-token cap | One greedy pass |
| 3 | Sampled suite | Same 40 requests, thinking disabled × 3 seeds | Same sampler as slice |
| 3 | Agentic suite | 60 tasks across six projects | One greedy pass; project-group intervals; failures stay denominated |

Level 2 is the complete development comparison, not just the broader120 panel. Level 3
replaces the three small slices with their full sets; nested rows are not independent
extra observations. The agentic slice completes only 5/12 Q4KM and 7/12 NVFP4, versus
37/60 in each full suite, identically across all three arms. Keep this coverage limitation
visible instead of selecting a more favorable slice after seeing results.
Measured costs are below for [routine cohorts](#routine-dev-cohorts),
[thinking, sampled and diagnostics](#measured-cost-of-thinking-and-sampled-coverage),
and [agentic panels](#agentic-coding-panels). Each distinguishes request/task time from
whole-arm allocation and projected slices from standalone execution.

## Routine DEV cohorts

Screen categories: 15 code, 12 documents, 10 reasoning, 10 conversation, 8 structured/tool,
5 writing. Input bands: 30 below 512 tokens, 18 at 512–2047, 9 at 2048–8191, 3 at 8192–16384.
The early-answer cap makes this a progress indicator; broader requests retain longer
answers. Category estimates are noisy. Broader categories 30/25/20/20/15/10 and input
bands 60/36/18/6 preserve breadth. Prefix groups split 3 code/3 structured, each under
minimal/coding/tools. Eight measured application histories remain in request coverage.

Tier `screen-v2` is a broader training-progress screen keyed by scenario: 14
`thinking-on` with thinking enabled and 256-token caps; 128-token caps for 12
`agentic-coding` (project-replay histories and tools-harness requests, run as plain
requests), 16 `chat-writing`, 6 `reasoning`, 6 `coding-requests` and 6 `long-documents`.
Every request is its own group and thinking appears only in `thinking-on`. It has no
length-band rule and never qualifies a primary scenario; its `agentic-coding` rows report
emitted tokens per second, not assigned tasks. Training campaigns and role `train` still
bind `screen`, whose rules are unchanged.

`prepare-checks` accepts schema 1 with authenticated `requests`, `harness`, `live`
comparison specifications, producing workloads and multi-arm `*-establish.json` specs.
Use them to establish missing controls, then bind references for candidate-only execution.
One-time multi-arm control establishment is timed separately; the 120-second deadline of
`screen` and `screen-v2` applies to routine candidate-only execution and complete training
interruptions.
The [bank definition](../benchmarks/definitions/prompt-bank-v1.json) owns source identities
and the 6K TRAIN bank; smaller evals do not change training data. Targets remain Qwen3.5
4B Q4KM/NVFP4, with separate reference records.

Legacy short120/full600/harness90/live×3/sample120×3 evidence keeps its original meaning;
these are supported readers, not routine defaults. Sampled slices use seeds 8101/8102;
comprehensive sampled sets add 8103. Extra repetitions answer explicit uncertainty.

These are reused DEV cohorts. Independent confirmation requires fresh curation and
access receipts; a new label supplies no unseen data. Never consume heldout24 aliases.
Public dialogue is partly synthetic, planning dominates non-arithmetic reasoning, and
long inputs are mostly papers. Length is not difficulty; this is not measured traffic.
One-project trials cannot establish universal transfer. Workflow regressions cannot be
rescued by request scores. Use the measured per-panel costs below to budget the complete
Level 2 comparison; the broader request panel alone does not represent its cost.

The four shared routine cohorts have these measured costs for final export `405e326b…`.
Target-only and Baseline columns are saved historical request/task seconds; W1_M was
executed candidate-only. Final panel wall includes its loading, warmup and bookkeeping.
These costs describe each format separately and do not imply matched timing intervals.

| Format / cohort | Saved target s | Saved Baseline s | Final W1_M s | Final panel wall s |
| --- | ---: | ---: | ---: | ---: |
| Q4KM / screen | 45.9 | 34.1 | 33.5 | 38.5 |
| Q4KM / broader120 | 261.3 | 183.8 | 195.5 | 202.7 |
| Q4KM / prefix18 | 23.5 | 13.9 | 14.4 | 21.4 |
| Q4KM / live12 | 81.3 | 58.8 | 53.5 | 60.4 |
| NVFP4 / screen | 41.5 | 30.8 | 30.9 | 35.3 |
| NVFP4 / broader120 | 243.9 | 172.2 | 182.3 | 188.2 |
| NVFP4 / prefix18 | 22.3 | 13.0 | 13.5 | 17.1 |
| NVFP4 / live12 | 54.8 | 42.1 | 39.7 | 48.8 |

### What each panel resembles

Measured on the Q4KM target-only arm; the training column is the frozen 6K TRAIN bank.
The earlier 220,095-update state was trained on the 15,647-capture corpus.

| Property | 6K TRAIN bank | Training screen | DEV requests | Live tasks |
| --- | ---: | ---: | ---: | ---: |
| Mean input tokens | 625 | 1,556 | 1,366 | 4,747 context, 644 new per call |
| Inputs of 2,048 tokens or more | 8% | 20% | 20% | 87% of calls |
| Output per request | to EOS or 256–2,048 cap | 110 mean; 47 of 60 hit 128 | 400 mean | 92 per call, 1,024 cap |
| Project `tools` harness prefix | 200 of 6,000 groups | none | none; harness panel separate | every call |

The screen sees only answer openings, and inputs there are longer than in training. Live
calls reuse a cached context and evaluate about seven new prompt tokens per generated
token, so drafter prompt cost matters most there. Function-calling prompts (Glaive) count
as structured requests without the project harness. None of these is measured user traffic.
The [TRAIN expansion](../results/train-bank-expansion/result.md) adds 874 whole tool
sessions in the live harness format (1.6K–6.8K tokens, about 12% of positions supervised)
on separate TRAIN projects; it does not change these DEV panels.

The new agentic panels resemble focused library maintenance with a checked follow-up:
44 seeded bug fixes, eight test-writing tasks, four features and four refactors.
Initial context averages 16,304 tokens (11,523–19,865), drawn from relevant source.
Each style appears twenty times; the slice uses two styles per project. The 1,024-token
cap applies per assistant call, with at most sixteen calls per task. These small
authored patches exercise real sandboxed
tools and growing context, but do not model hours-long production issue resolution.

## Reusable references

`record-reference REGISTRATION REGISTRY` accepts schema 1 with authenticated `comparison`
(the desired cohort) and completed `result`, plus source `arm` and zero-based `rep`.
It authenticates whole source-panel completeness, selected raw responses/counters and
exact unchanged task definitions. Projection from a larger complete panel is explicit;
partial/invalid panels cannot establish references. Changed caps require new evidence.

The `artifacts/benchmarks/references` registry keys records by protocol and model content identity. Its first
canonical observation is reused, never overwritten. Separate observations remain under
`observations/`; deliberate repeats cannot silently replace the reference. Raw result,
specification and response/transcript receipts remain attached. Model identities persist
even if obsolete weights are later retired with receipts; executing weights still requires
full authentication.

Each record binds the depth its arm actually ran at: its protocol is the panel protocol at
that arm's depth (the arm's `depths` entry, otherwise the top-level `depth`), so a Baseline
recorded at depth 4 has a different registry key and cannot stand in for depth 3. A
reference from a per-arm panel is interchangeable with one from a uniform panel at the same
depth. Records made before per-arm depths authenticate unchanged.

Candidate-only comparison specs contain one `candidate` arm and `references` mapping
`target`, `baseline` and optionally `prior-leader` to authenticated registry records.
A saved reference is checked against the depth its name is declared at in `depths`
(default the top-level `depth`); a mismatch is refused.
Preflight refuses missing, damaged, incomplete or incompatible evidence before training.
Protocol binds runtime/server/libraries, target precision, context/depth, role, exact
messages/tools/caps and generation policy. Cached target signatures validate fresh greedy
outputs/stopping. Hardware/driver identity is checked at execution. Reports distinguish
fresh rows from historical summaries and report acceptance differences with source-group
uncertainty. Historical speed ratios are descriptive, without paired timing intervals.
Changed runtime/hardware needs new controls; consequential close speed decisions need
fresh matched trials. Filesystem/tool tasks retain whole-episode failure denominators.

### Current protocol

Request policy v3 (`native-greedy-request-v3`, `native-live-v3`) serves with runtime-v8
(`artifacts/native/runtime-v8`) on the native Linux host, exact verification, depth 3,
`--cache-ram 0`, F16 KV and 32,768 context. Runtime-v8 is runtime-v7 plus
`kernel_recovered_imma_v1`, the recovered tensor-core one-bit kernel
([historical profiling](#round-profile)); runtime-v7 is
runtime-v6 plus `stop_token_cache_v1`, which keeps a stopping token out of the slot cache
when it was an accepted draft ([stop-token cache](../results/stop-token-cache-exactness/result.md)).
Target, Baseline and leader references exist for both targets on the four routine cohorts
([native Linux references](../results/native-linux-references/result.md)) for the earlier
leader, export `5749a05f…`. The provisional acceptance leader is export `ef068eba…` (owner
decision 2026-11-19, [fused data expansion](../results/fused-data-expansion/result.md)).
Its saved references are the Q4KM 60-request screen (`93bd262f…`, used by
`specs/q4km-screen-leader-ef068eba.json`) and screen-v2 (`6d64cd3f…`, used by
`artifacts/benchmarks/screen-v2/q4km-screen2-leader-ef068eba.json`). Screen-v2's target and
Baseline references come from the three-arm run in `screen-v2/runs/q4km-screen2/`
(frozen source `060915bf…`). The other `*-leader.json` specifications still name
`5749a05f…`. Thinking, sampled and agentic references have not been re-recorded on this host. The shared root is `artifacts/benchmarks/runtime-v8-linux-01/`:

| Path | Contents |
| --- | --- |
| `establish/` | Three-arm (target, Baseline, leader) specifications, one per precision and cohort, using the lean workloads in `references/runtime-v6-depth3/lean-*` |
| `runs/` | The source panels the references authenticate; never delete while referenced |
| `registrations/`, `references.json` | `record-reference` inputs and the registry record of each panel and arm |
| `specs/` | Candidate-only specifications with target and Baseline references and the leader as a placeholder candidate (`*-candidate.json`; `q4km-screen-candidate.json` is the training screen), `*-leader.json` that add the leader as prior leader, and the build and round-profile specifications |
| `executed-sources/` | The frozen code that ran the panels |

Swap the `candidate` drafter in a copy of a `specs/` file to check a new state. Records of
earlier protocols stay valid for their own runtime and host: runtime-v7's WSL records are in
`artifacts/benchmarks/runtime-v7-depth3/` (including the scenario-level specifications), and
runtime-v6's in `artifacts/benchmarks/references/runtime-v6-depth3/`. A comparison refuses
every reference whose runtime, protocol or hardware differs from its own, so WSL controls
cannot serve Linux runs. Runtime-v6, v7 and v8 give identical outputs and draft counts, so
their acceptance is comparable; speed ratios across hosts or runtimes are not.

## Prompts and captures

`curate` authenticates pinned sources and native token counts. `admit-bank` rechecks
selected fingerprints and known/opaque exclusions. Labels follow requests rather than
incidental context words. Tool stages are explicit; translations name a destination.
Optional `development_replays` retains eight first-file-read histories from measured
project trials, including failures, once per source group. Actual tools/messages and
transcript identities remain attached. Optional `harnesses` adds the intended `tools`
prefix to 100 TRAIN code-edit and 100 TRAIN tool groups. Preserve their ancestry/roles;
the alternate `coding` prefix stays outside TRAIN.

Selection keeps category/subtype/length marginals and required examples. It can choose
shorter complete records within cells to fit 399 decimal GB of maximum raw FP16 features,
leaving about 1 GB for metadata under 400 GB. FP32 raw features are twice that. No padding/
truncation manufactures coverage. Exact inputs/caps set the maximum, EOS the actual size.
These are dataset planning ceilings, not global disk limits. [Data](data.md) owns formats,
partial tails, mixtures and ancestry.

`generate-sessions` builds TRAIN coding projects from CommitPackFT repository groups that
share no repository with the curated pool, skips groups whose hash marks them as DEV, keeps
permissive licenses only and drops trailer and contact lines from commit messages. Each task
copies two to eight parseable files, asks for the commit's change and checks that the file
changed and every file compiles. It runs the live harness (`tools` system prompt, the five
file/test tools, 16 turns, 1024-token calls) with the target alone and records transcripts
and responses; it resumes completed tasks, and an optional `skip` starts after earlier tasks
of the same seeded order. Task success is not required: the target's own
greedy turns are the supervision. `select-expansion` selects a TRAIN expansion bank from the
curated pool, new public sources (`math`, `oasst2`) and session transcripts, converting each
session into one [session record](data.md#session-records). It excludes base-bank, protected
and heldout identities and token prefixes, fills `source|subtype|band` quotas in seeded
order, rechecks tokenization and forecasts maximum FP16 features against a declared ceiling.

Long-project sessions start at 11–20K tokens of context, as the agentic suite does, and
come from CommitPackFT single-file commits placed inside their full GitHub snapshot.
`plan-long-projects` ranks the source's repository families in seeded order and keeps one
permissive, parseable change per family. It excludes the DEV agentic projects and the
Boltons confirmation project by repository family, renamed or prefixed names and upstream
commits from the agentic definition and its lineage audit, plus curated-pool repositories,
existing TRAIN session projects and DEV-marked groups. Snapshots at the pinned commit are
fetched outside product code into a manifest of URL, commit and archive SHA256.
`prepare-long-projects` (CPU tokenizer only) reads each authenticated archive and refuses
it unless every root licence file is MIT, BSD, Apache-2.0 or ISC text, the snapshot holds
the commit's new file exactly, no workspace path names a protected project and no file
matches protected upstream code (13-token shingles, at least twelve shared and 35%
containment, or a whitespace-insensitive exact copy). The workspace keeps up to the declared
number of parseable Python files nearest the changed file, with the changed file at its
pre-commit contents. The user message gives whole relevant files (direct imports, then
importers, then nearest files, the changed file last) followed by the commit message,
trimmed to the declared token band. The check compiles every file and requires the changed
file to differ. `generate-sessions` then runs these tasks when its specification names the
preparation result in the optional `prepared` field; a specification without it builds
the original CommitPackFT projects unchanged.

`select-expansion` takes these optional fields; omitting all of them keeps the original
selection. `thinking_quotas` (with `thinking_output_cap`) selects pool or source prompts
under the same quota keys and renders them with thinking enabled: the row carries
`thinking: true` and the enabled template's token identity, so `capture` writes it as a
thinking-on record. `session_input_limit` (16,384 to 32,768) keeps session turns beyond
16K tokens; such records use length band 4. `excluded_mixtures` excludes every record
identity, group and alias of corpus-v1 mixture components, `excluded_workloads` the
task identities of comparison workloads, and `additional_exclusions` further protected
identity lists such as the confirmation reserve's protection file.

Capture resumes the exact specification in its existing output: authenticate completed
`progress.json` records and skip their IDs. Keep incomplete attempt directories and
failure receipts. Before restarting, inspect `attempt-N/owner.json` against process
birth/boot and actual GPU clients; a missing controller or tool session does not prove
the native process ended. Preserve healthy owned work. A changed bank, selection, target,
precision or policy needs a new specification/output rather than editing the old one.
Use the recorded source when recovering an interrupted execution; checkout edits do
not replace its provenance.

Unattended execution needs a persistent host session or detached process with a recorded
controller identity and owned log. Verify the native owner and advancing validated
records before handoff. Read-only inspection does not require launching another teacher.
Completion requires the terminal result, exact requested IDs and product validation;
an existing data directory or a live process alone is insufficient. A user cancellation
ends the allocation; old specifications do not authorize restarting it.

[`capture`](../benchmarks/capture.py) binds teacher/runtime/tokenizer, bank/IDs, dtype,
context, byte ceiling, exclusions and supervision policy. Every new record passes the
bounded product loader before publication: hashes, geometry, finite values, token/label
arrays and EOG. Validation receipts and partial attempts stay with ignored raw data under `artifacts/`.
[FP16 adoption](../results/fp16-storage-adoption/result.md) qualifies W1_M/Q4KM storage;
training converts it to FP32 on the device. It does not establish lifetime/other-family equivalence.

### Replay and batched writing

The capture helper's optional fifth argument `replay` raises its output buffer to 512
positions and accepts requests with `replay: {"chunk": N}` and spans; without it the helper
behaves exactly as before. `replay-tokens` (schema `token-replay-v1`) binds `source`, the
replay-capable `binary`, `libraries`, `target`, `corpora` and/or `streams`, `ids`,
`feature_dtype`, `context`, `chunk` (1–512) and `capture_limit_bytes`, holds the GPU lease,
resumes completed records like `capture` and refuses a target that differs from the records'.
`replay-agreement` (schema `replay-agreement-v1`, CPU) binds `reference` and `replay`
corpora and optional `ids`, `bands` and `rows`. `write-batched` (schema
`batched-writing-v1`) binds the server `binary`, `target`, reference `corpora`, `ids`,
`concurrency` (1–64 slots per level), `slot_context` and `seed`; each level starts its own
server with `-np` slots and `slots × slot_context` context, warms it with one short request,
then sends every prompt through that many concurrent requests. Server launches outside this
command keep one slot.

`plan COMPARISON.json` reports native units/warmups; `verify-inputs` hashes models/runtime.
The older schema 1 [metadata example](../tests/fixtures/benchmark-plan.json) remains supported.
Training CPU preflight is in [execution](execution.md). Neither grants authority.

## Native comparison

[`native-comparison-v1`](../benchmarks/comparison.py) binds build/server/libs, target,
arms, workload, repeats/warmups, context/depth, role and tier. References use `path`,
`sha256`, `bytes`, relative to the specification or absolute. Fresh control runs start with `target`; cached runs execute speculative arms only.
For fresh greedy request comparisons with custom arm names, set `paired_control`
to a measured drafter name. The pooled and per-harness `paired_against_baseline`
tables then compare the other drafters against it. Without that field the runner
looks for `baseline`, then `stock`, and leaves those tables empty if neither exists.
Keep external baselines and candidates distinct. Server/libs must match their build.
Role `train` is accepted only for a fresh `screen` tier without saved references or
calibration. A seen-prompt check measures training exposure only. Every
existing `dev` and `confirmation` specification keeps its meaning.

Greedy arms must match target token IDs, text and stopping; actual returned generation
settings are checked. Native servers set `GGML_CUDA_DECODE_CONSISTENT=32` so verification
batches of up to 32 tokens use one-token arithmetic; without it greedy outputs differ after
near-ties. Its cost and depth limit are [measured](../results/cuda-decode-consistency-cost/result.md). Accepted/proposed counters reconcile with independent native logs;
fallback-only arms are refused. Correction/bonus tokens are not accepted drafts. Zero
proposals make acceptance unavailable.

Request time covers pretokenized HTTP completion including prefill/decode, excluding
rendering/tokenization/load/warmup. Live time includes harness/tools. Models are loaded
and warmed, thinking disabled unless explicitly enabled in the frozen task, KV F16 and draft policy fixed. Independent requests/tasks
start with empty caches; live sessions reuse prefixes after their first call. `gpu.txt`,
commands, loaded libraries and ownership receipts identify execution. The lease preserves
other tasks' jobs.

Reports use total tokens/total time, acceptance totals, EOS/cap counts and category/length/
harness breakdowns. Panels draft at depth 3 for both targets (`--spec-draft-n-max`),
so a round proposes at most three tokens; 53% acceptance means about 1.6 accepted per round.
Depth 3 is Baseline's best exact depth and within about 1% of each measured drafter's own
best ([depth fairness](../results/draft-depth-fairness/result.md)); the earlier depth 2
overstated W1_M/Baseline speed ratios by about 8%. Fixed depth 3 remains the track for
acceptance diagnostics and comparisons.

For deployment speed, an optional `depths` mapping serves named drafting arms at their own
depth, for example `"depths": {"baseline": 4, "candidate": 3}`; other drafting arms keep
the top-level `depth`. It may name measured drafting arms and saved non-target references,
never a target-only arm. Omitting it keeps the previous behaviour and protocol identity.
When present, the panel protocol gains `arm_depths`, each arm's server runs with its own
`--spec-draft-n-max`, and results record `arm_depths` plus a `depth` beside each summary's
counters and `derived_rounds` (null for target-only). `live` and agentic specifications
accept the same field. Drafting arms run with `--spec-type draft-dflash`, which also serves
DFlash2 files (the runtime detects their selector). An optional `speculation` mapping, with
the same naming rules as `depths`, serves an arm with another native type. The other
supported values are `"draft-dspark"`, for example `"speculation": {"dspark": "draft-dspark"}`,
so a DSpark file runs with its Markov head, and `"draft-mtp"`, which drafts with the target's
built-in multi-token head: name the target file itself as that arm's drafter (the server then
loads the target a second time, although the head needs no drafter file). When present, the panel protocol gains
`arm_speculation` and each response's reported mode must match its arm. Omitting it keeps
the previous behaviour and protocol identity. An optional `shortlists` mapping, with the
same naming rules but only for measured `draft-dflash` arms (not saved references), attaches
an authenticated [vocabulary shortlist](#native-vocabulary-shortlist) sidecar to that arm's
server (`--spec-draft-shortlist`), for example `"shortlists": {"baseline": {"path": …,
"sha256": …, "bytes": …}}`; it needs a runtime built with `vocabulary_shortlist_v1`. When
present, the panel protocol gains `arm_shortlists` (name to sidecar SHA256) and that arm's
protocol gains `shortlist`. Omitting it keeps the previous behaviour and protocol identity.
Summaries therefore add `derived_rounds` (emitted − accepted − requests: each round emits
its accepted drafts plus one target token, and the first token comes from prompt processing)
with proposed, accepted and emitted tokens per round. On the 1,200-request Q4KM panel this
matched the native round counters within 0.1%. Requests ending at EOS match exactly; a
request stopped by its token cap can count one round more than the runtime's draft-round
counter, consistent with a final capped token emitted without a draft. `speed_vs_target` and `speed_vs_baseline` divide each arm's tokens/s by
that control's; against historical controls they are descriptive, not paired timing.
`server_prompt_seconds` and `server_prediction_seconds` sum the native server's own
prompt-processing and token-prediction partitions (null when a historical row predates
them). Drafters add prompt work, so keep the split visible: in the live panel it cancelled
the decoding gain ([standing](../results/he4broad-final-standing/result.md)). That extra time is
runtime overhead shared by every DFlash-style drafter: host-side feature copies and larger
context checkpoints, not drafter compute ([prefill overhead](../results/speculative-prefill-overhead/result.md)).
Runtime-v6 removes most of it with outputs identical to runtime-v5
([fixes](../results/drafter-prompt-overhead-fixes/result.md)); panels use its successor runtime-v8.
Servers run with `--cache-ram 0`: the RAM prompt cache saved the previous request's state
before each new one (about 90 ms per request, outside `server_prompt_seconds`) and nothing
reused it. Live sessions reuse their prefix from the slot's own cache, which stays on.
Paired group bootstraps preserve category composition and keep repeats/
variants together. Sparse strata make intervals unavailable. Multiple candidates
also receive adjusted intervals. If any draw loses its acceptance denominator,
the acceptance interval is unavailable and reports the number of valid draws.
The speed interval still uses every draw. Wide intervals are inconclusive. Compare matched arms within
targets, without pooling away regressions or mixing absolute scores across changed eras.
Sampled mode declares temperature/top-p/top-k/min-p, fixed seeds and target/runtime-bound
qualification. The new cohorts use temperature 0.7, top-p 0.9, top-k 0, min-p 0 and no
repetition/frequency/presence penalties, matching the retained sampled setup. The target
sampler defines the output distribution; exact sample-and-match/rejection verification
preserves it mathematically. `verify-sampler` tests both native algorithms, zero support
and EOG against controlled probabilities. Passing finite tests qualifies the implementation
within that scope; it does not prove neural output quality or all distributions.
The maintained serving policy uses greedy draft proposals and target sample-and-match:
it draws a target token at each accepted position and keeps a draft token only when
it matches. Fixed-seed paths can therefore coincide across arms under consistent32.
Rejection sampling is also verifier-tested, but is not this serving policy.
Pair the same request and seed across arms, keeping all seeds/variants within their source
group in the bootstrap. Compare aggregate emitted tokens / total request seconds, with
paired source-group 95% intervals. Outputs can differ despite identical seeds: do not
assert greedy equality, equal response quality or matched completion latency. Sampled
throughput is one required scenario, never a substitute for greedy or application evidence.

### Thinking and sampled cohorts

`thinking-slice`/`thinking-suite` contain 12/40 requests with `thinking: true` and
2,048-token answer caps. Selection is fixed before measurement: take coding and reasoning
requests from broader120, sort each category by SHA256 of `scenario-levels-v1:` plus its
source group, then take 20 per category; the slice takes six per category from that order.
`sampled-slice`/`sampled-suite` use the same IDs and caps, with thinking disabled and two/
three seeds. The slice is nested, not independent confirmation. Both target precisions
use the same selection. Admission checks independent source groups, balanced coding/
reasoning counts, thinking policy, caps and the fixed sampled settings above. Omitted
thinking means the existing disabled default. An enabled template changes token identity, so its old token hash
cannot be reused; native rendering and raw request/response receipts bind the new prompt.
The runtime receives `chat_template_kwargs.enable_thinking: true` for rendering; direct
completion consumes that tokenized thinking prompt. Greedy verification still compares
all generated tokens, content and stopping exactly, including reasoning and cap stops.

`record-reference` also admits qualified sampled panels. It retains every seed-specific
raw signature, without requiring cross-arm equality. Projection may select tasks and a
subset of source seeds; the source panel must still be complete. Existing greedy reference
identities and the campaign screen are unchanged. Sampled references use
`native-sampled-request-v3`; greedy and sampled controls cannot mix.

### Measured cost of thinking and sampled coverage

The final S4 data-curve export `405e326b…` was measured with runtime-v7, depth 3,
cache-ram 0 and exact verification on the RTX 5080. These are summed request seconds
per arm; full panel wall includes load, warmup and teardown. Level 2 costs project the
fixed request/seed slice from the completed Level 3 run, so their independent startup
cost is not measured. The 12/40-request thinking sets use one seed; sampled uses 12×2
and 40×3. Both drafters matched target-only exactly on all greedy outputs. Both native
sampler qualifications passed; all observed sampled paths also matched under the fixed
seeds, although sampled validity does not require that equality.

| Precision / cohort | Target request s | Baseline request s | W1_M request s | Full panel wall s |
| --- | ---: | ---: | ---: | ---: |
| q4km-thinking-slice | 100.9 | 58.9 | 66.4 | projected slice |
| q4km-thinking-suite | 342.2 | 196.8 | 225.0 | 797.6 |
| q4km-sampled-slice | 103.4 | 78.2 | 81.8 | projected slice |
| q4km-sampled-suite | 635.0 | 478.5 | 501.5 | 1658.5 |
| nvfp4-thinking-slice | 75.5 | 45.5 | 50.9 | projected slice |
| nvfp4-thinking-suite | 272.6 | 158.4 | 179.8 | 630.2 |
| nvfp4-sampled-slice | 105.9 | 80.7 | 86.2 | projected slice |
| nvfp4-sampled-suite | 619.7 | 476.4 | 499.5 | 1636.2 |

The separate 20 agentic and 20 thinking diagnostic windows add 10.6 seconds to the
training-time measurement: 2.9 seconds agentic and 7.7 thinking. The combined 160-window
pass took 20.6 seconds and preserved all original 120-window metrics exactly. The Q4KM two-update resident pilot measured a complete checkpoint/export/screen/restore/next-
sample interruption of 73.4 seconds, below the 120-second budget. Its supplementary groups
added 4.5–4.6 seconds per resident pass; startup and standalone timings remain separate.

### Scenario reports and decisions

`scenario-report SPEC OUTPUT` accepts `schema: scenario-report-v1`, `level: 2|3`,
`candidate`, authenticated evidence in `panels`, and `confirmation: null` (or
an authenticated successful fresh Level 3 report). Each suite has one data role.
DEV and confirmation share target, runtime, context, GPU and driver identity
and the same candidate, Baseline and any prior-leader model content. Arms may
run at different declared depths. Each panel reports its `arm_depths` and
retains its own scenarios. Primary panels
cannot duplicate a scenario. The names `screen`, `prefix`, and `live` are supplementary
and do not replace the dedicated agentic suite. Level 3 requires the full thinking,
sampled and agentic suite tiers; a pilot or slice cannot supply its primary coverage.
Fresh confirmation needs at least 20 requests per request scenario and 15 agentic tasks.
Its thinking and sampled requests keep the same mode, cap and sampling policy as DEV;
sampled confirmation requires three fresh seeds and authenticated sampler qualification.
Use separate reports for Q4KM and NVFP4.

Each panel accepts a result artifact reference directly, or an object containing
authenticated `result` and desired `comparison` references, plus optional `references`
mapping every measured arm to its saved registry record. The latter projects a fixed
slice from a complete source suite. Before projection, the reader verifies
the captured specification, workload, GPU record, protocol, launch commands,
model identities, task order, seeds and the complete rows saved in `progress.json`.
Fresh live runs save launch receipts too. A live pilot cannot be registered
under the pilot request protocol. Older sources lacking the full receipts
cannot establish a fresh scenario. Previously registered historical controls
retain their separate verification and scope.
Registry proofs must bind that same simultaneous
source execution and the exact selected rows; unrelated historical controls cannot gain
a fresh interval this way. Projected panels retain source allocation time separately and
leave standalone slice allocation time unavailable. The joint reports use this contract
for both slice and suite references, including the agentic evidence.

Reports include speed versus target-only and Baseline, paired 95% intervals for fresh
matched arms, acceptance, drafter bytes, and recorded resident GPU MiB. Application panels
also show completed/failed strata and completion counts; a completion regression cannot
pass the verdict. Agentic speed is assigned tasks divided by total primary task time,
including tools and failed tasks; it is not generated-token throughput. Project groups
stay together in the bootstrap. Loop-detection cost stays in raw cost reporting while
the repeated detection call remains excluded from primary task time. Request scenarios
use emitted tokens per request second. `arm_elapsed_seconds`, when recorded, includes model load, warmups and
teardown; summed row seconds measure only the panel requests/tasks. Resident memory
is a device-wide after-load observation, including target, KV, drafter and desktop; it
is not peak allocation or incremental drafter memory. Older runs without this receipt
report memory unavailable. Historical speed ratios never acquire paired timing intervals
through re-reporting. Source-group intervals cover prompt variation, not between-run drift.
The [joint final-candidate standings](../results/scenario-benchmark-levels/joint-standings.md)
include every primary scenario for both levels and formats. Thinking/sampled regressions
prevent a faster claim on both formats; Q4KM agentic also fails the interval rule, while
NVFP4 agentic alone narrowly passes it. Neither outcome supplies missing fresh timing
intervals for the ordinary request scenarios or replaces fresh confirmation.

### Frozen request confirmation reserve

`artifacts/benchmarks/scenario-levels-01/confirmation/` holds
120 frozen role-`confirmation` requests: 20 each coding, chat/writing,
reasoning, long documents, thinking-on and sampled. The agentic confirmation suite
is a separate workload. Sources are MBPP sanitized, BIG-Bench Hard, GovReport through
LongBench, and newly authored chat/writing. The frozen source revisions, licenses,
selection/access receipts and exact overlap checks live beside the bank. Source families
are disjoint from the current TRAIN and DEV banks; this is not a target-pretraining or
semantic-deduplication claim. `specs/` freezes both target formats and fresh sampled
seeds 9101–9103 without running inference.

Future training and DEV admission must include `confirmation/protection-v2.json` in
its exclusions, alongside the existing opaque protected identities. Do not change
historical specifications. `protection-receipt.json` authenticates this union and the
superseded first union, which incorrectly included TRAIN identities and was corrected
before use. `access.json` and `ancestry-audit.json` record curation-only access and no
training, calibration, selection or inference consumption. A confirmation run is a
separate explicit operation after the DEV verdict is eligible. The owner spent the Q4KM
allocation on 2026-11-21 for the 284 MB file. The original access receipts document the
state before that run. See [release qualification](../results/release-qualification/result.md)
for the seven completed suites. Keep the spent reserve out of routine decisions.

## Depth calibration

`calibrate-depth SPEC [OUTPUT]` picks the draft depth to serve a trained drafter with on a
given target, runtime and GPU, in two to four minutes. It is separate from training and
from the fixed benchmark depth. Schema `depth-calibration-v1` names an authenticated
greedy DEV `comparison` (runtime build, server, libraries, target, workload, context),
the `drafter`, `tasks` and `cost_tasks` counts, `survival_cap` and `cost_cap` output
caps, `max_depth` (2–15) and `exact` (exact verification, `GGML_CUDA_DECODE_CONSISTENT=32`;
false sets 0). Example: [panel calibration](../results/draft-depth-calibration/spec-example.json).
Calibration resolves the drafter by its exact artifact hash and uses the matching
arm's shortlist and speculation settings. Ambiguous matches are refused. A separate
drafter is allowed only when no arm-specific serving settings apply.
Servers take the benchmark arguments, including `--cache-ram 0`; calibrations recorded
before that change also counted the RAM prompt-cache save in their request overhead.

It runs under the GPU lease:

1. A survival run drafts at `max_depth` on `tasks` requests spread over categories and
   input lengths. The server's per-position counters give the share of rounds whose first
   *i* drafts were all accepted.
2. Short cost sessions at every depth from 0 (target only) to `max_depth` run `cost_tasks`
   requests chosen across input lengths. Each gives decode milliseconds per round, split
   into the drafter's own forward (server `dur` counter) and the rest (target verification
   and round overhead). The target cannot verify a batch without a drafter in this
   runtime, so the target part is measured through the drafting path.
3. The model predicts tokens per round at each depth by splitting each deep round's
   accepted run into rounds of the shallower depth. Summing per-position shares instead
   undercounts accepted drafts per round at shallow depths by up to 14%. It combines this with the round cost
   into decode and complete-request tokens/s. Complete time keeps the survival run's
   per-request prompt and request overhead, scaled by the measured ratio for target only.

`calibration.json` in the output records identities (build, server, libraries, target,
drafter, workload, GPU, code), settings, the cost curve, survival shares, predictions,
the best depth, depths within 2% of it, the gain over target only and per-category best
depths. Other per-request rows and server logs stay in the session folders. Cite the
record by its path and hash. Measured accuracy against panels is in
[the result](../results/draft-depth-calibration/result.md). Predictions are for the
calibration's own capped requests; outputs do not check exactness, which remains the
benchmarks' job. Category recommendations rest on few rounds.

## Round profile

The [S4 timing study](../results/round-profile-baseline-s4/result.md) used a
patched server and a dedicated Nsight parser. Current profiles use `profile-native`.
The historical [build scripts, profiler and kernel harness](https://github.com/philippesic/BitDraft/tree/94c79bff21251fe1c9cec7078bfcc71406fa8828)
remain together at that revision. Use it to reproduce the offline simulator,
RSR tests, patched runtime builds or the former owner-policy report.

## Live application and instructions

`prepare-project-workflows` freezes source/recipes and verifies broken, repaired and
followup controls in real project modules. `prepare-panels` creates live inputs and 30
fixed-history groups; `prepare-checks` selects 6 of those groups under `minimal`, `coding`, `tools`. Record instruction origins;
identify authored alternatives. Treatments replace system messages, retaining task facts.

`live` executes list/read/replace/write/test tools in isolated copies. Bubblewrap protects
checks and excludes network, credentials and host source. Reads support ranges; edits
require unique matches; truncation is explicit. Reset each task; count both initial and
followup phases. Limits: 16 turns/900 seconds per task, 1024 tokens per call. Retain warmups
outside primary totals and reconcile their counters. All failures/timeouts stay denominated.
Report completion, whole-task/model/tool/overhead time and greedy trajectory/filesystem
agreement, including shared failures. Faster incomplete work is not a win. Deployment
claims need trials in the intended application/configuration.

Live greedy agreement is checked, not guaranteed. A call that ends on an accepted draft
used to leave that draft in the slot cache, so the next call reused one more cached token
than target-only, batched its new prompt differently and could flip a near tie; under
runtime-v6 S4 diverged this way on 1 of 12 Q4KM and 2 of 12 NVFP4 tasks. Runtime-v7 drops
the stopping token and anything after it from the cache, so drafter arms leave the cache
as target-only does. A diverged arm still makes its panel unusable for `record-reference`.

## Training and selection

[`training-campaign-v2`](../benchmarks/campaign.py) binds intent, candidate-only screen,
initial drafter, optimizer-time cadence, failure policy and `maximum_pause_seconds` ≤120.
`campaign-preflight` validates roles, model/data/source and saved controls on CPU. V2 is
the only runnable format. Pilots accelerate cadence for tests while retaining all 60 prompts.

Boundary/final checks keep the same trainer and Adam/RNG state alive. Completed gradients
are released; trainable parameters and optimizer moments use a CPU mapping of that
worker's just-published checkpoint while frozen model buffers remain on GPU. File-backed
pages can be reclaimed instead of retaining another anonymous-memory model copy.
The candidate runs under the same owned GPU lease,
then trainable state returns before the next update. This avoids reconstructing the trainer.
GPU memory and host paging still require measured qualification for a new model/hardware.
A new acceptance leader
publishes a reusable reference; later checks compare with that record without rerunning
its model. The candidate must beat that leader by more than the paired source-group
interval in `historical_comparisons["candidate/prior-leader"]`; otherwise the earlier
state stays leader ([selection](domain.md#selection)). Invalid/partial evaluations never select.
Adam/RNG/cursor restore exactly; changed recipes/data require explicit continuation.
`training-boundary` and next `training-ready` journal events measure save/export, evaluation,
selection bookkeeping and restoration through next sample readiness.
The next sample must be materialized before readiness is
recorded; its cold data-loading cost counts in the pause. Capture caches and background
loads are released before native evaluation. A proposed leader stays pending until the full pause passes.
Boot/controller changes make
that interval unavailable. The campaign records interruption budgets and refuses continued
budget qualification after an overrun; final evaluation has no subsequent resume interval.
Initial startup is separate. Preserve all costs and incomplete attempts.
An optional authenticated `initial_reference` reuses the exact initial drafter's compatible
screen; it does not require another initial inference pass. Recovery retries a whole
incomplete candidate screen in a new output directory, retaining the failed attempt.
Normal repeated checks use one training worker. Journal capacity may rotate it into a
new supervised worker while preserving global budgets and durable recovery; that
rotation is not a check pause and does not count against the pause budget.
Recovery of a final check at the update guard reuses its completed evaluation and does
not launch another identical screen.
`initial_drafter` must match a completed producer bound to the durable parent, or a
zero-update export derived from that parent. An arbitrary same-name GGUF cannot seed a
campaign. V2's compatibility field `provisional_fast_leader` records an acceptance score;
it is not a throughput verdict. Archived V1 pilots used throughput to select the leader.
Replay those campaigns with their frozen source. Completed campaigns return idempotently without new runs.

For production, bind an authorized training intent, matching initial export, saved
60-request comparison and optional initial reference. Omit `pilot`, set cadence to 1800
optimizer seconds, `maximum_pause_seconds` to 120 and `evaluation_failure` to `stop`.
An intent's optional `model_update_seconds` sets a separate cumulative time allowance:
7200 requests two hours of optimizer work. `model-update-budget` is a complete campaign
stop with a final screen; the update-count guard still applies if reached first.
Run `campaign-preflight SPEC` before `campaign SPEC NEW_OUTPUT`; inspect with
`campaign-report OUTPUT`. Qualification recipes deliberately stop after a few updates;
copying their budgets does not create a production allocation. A new target precision
also needs matching teacher data and its own qualified controls.

Latest recovery, provisional fast leader and full-DEV incumbent are distinct.
[`suite`](../benchmarks/suite.py) prevalidates matching runtime/settings/role/target/arms.
`full-suite-v2` uses the lean one-pass panels and saved controls. `completed_panels`
reuses complete matching specifications, never partial blocks.
`candidate_bindings` references state/drafter/execution journals; completed producer or
boundary-publication receipts must bind the state to the evaluated export. Highest full-request score selects the experimental incumbent,
with earlier-update ties. Workflow/harness evidence stays separate; no deployment promotion.
Bindings may include a saved `prior-leader` as well as newly executed candidates. Each
must match that panel's authenticated model identity and retain its producer journal.
A ranking containing historical candidates is explicitly descriptive; close speed decisions
require fresh matched trials. Preserving a prior reference does not rerun its model.
The V2 suite's `targets` maps each precision to authenticated `requests`, `harness` and
`live` specifications, with optional `candidate_bindings` and `completed_panels`.
Use one greedy pass and the saved controls for every panel. Inspect individual outcomes
before interpreting an aggregate or recording an incumbent.

Diagnostics preserve RNG and report category loss/top1 on the original 120 fixed role-safe
DEV windows. An optional `groups` mapping in `training-diagnostics-v1` binds independent
`training-diagnostics-group-v1` artifacts with the same corpus/exclusions/windows fields
and exactly 20 fixed windows each, named `agentic-coding` and `thinking-on`. Each group
passes the same DEV/TRAIN/protected-identity and capture checks. Original top-level metrics
and reach-weight adaptation continue to use only the original 120 windows; group metrics
and elapsed seconds are separate. Agentic captures use measured DEV histories in the
TRAIN expansion's multi-span session format. Thinking captures use separate DEV requests
outside the 40 thinking comparison IDs, with target-generated thinking enabled. Both
report per-position top-1/prefix survival ([execution](execution.md#sampling-and-clocks)).
New training intents can bind the qualified 160-window configuration at
`artifacts/benchmarks/scenario-levels-01/diagnostics/training-diagnostics.json`.
Existing intents keep their bound diagnostics for exact resumption; the added groups do
not change the original 120 windows or their selection weights.
They are not acceptance. Measure the complete training interruption against the short
wall budget; do not stretch the training interval to accommodate an oversized check.
Keep model/data/evaluation/checkpoint clocks separate.
`campaign-report OUTPUT` needs no GPU: liveness, pointers, journals, learning/native scores,
costs/exposure. Attempts include retries; unique positions use actual label widths;
lifetime history stays unknown. Failed native attempts and controller failures remain
visible after recovery; a retained `failure.json` alone does not describe current health.
Inspect status, actual ownership and terminal journals before restarting. After code
changes, read `OUTPUT/binding.json` and run from its code snapshot under
`OUTPUT.parent/executed-sources/IDENTITY`, using the configured numerical interpreter:

```sh
BINARY_NUMERICAL_PYTHON=/absolute/numerical/bin/python /absolute/numerical/bin/python -B -m benchmarks --frozen campaign /absolute/SPEC /absolute/OUTPUT
```

Preserve incomplete evaluation blocks; their failure policy governs continuation. Per-run
retention bounds states/exports; global retirement preserves recovery/selected states
with receipts after two later segments.

## Qualification and closeout

`native-build` uses pinned source/headers/compiler, without old objects; helpers rebuild
rendering/tokenization/capture/verifier tools. It configures `LLAMA_USE_PREBUILT_UI=OFF`:
the pinned source downloads its web UI at build time, the published assets no longer pass
its own check, and servers run with `--no-webui`, so builds embed no UI. The build applies the measured sampled-EOG
repair (`rejection_eog_boundary_v1`) to the unpacked source; the bundle itself is unrepaired. Only the base bundle is supported by this command.
The old `source_edits` patch lists are rejected. Use the matching
[runtime fork](https://github.com/philippesic/llama.cpp) revision for newer builds.
Keep the build manifest and authenticate the server and libraries before comparison.
Trace builds are diagnostic, excluded from timing. `verify-greedy` independently
checks target argmax, prefixes, correction/bonus/EOG and counters. `verify-sampler` tests
both actual native algorithms on probabilities, zero support and EOG. CPU distributions
and neural GPU requests are separate evidence. `reduce-trace` only checks supplied structure.

`profile-native` owns/verifies/stops/reaps Nsight and checks expected/forbidden kernels and
layer counts. Integer/packing activation needs positive/negative controls; profiler time
is excluded. Follow [results/retention](results.md) and the pinned
[close-results procedure](../skills/close-results/SKILL.md). Extract and verify compact
measurements, figure inputs, failure denominators and executed-source identities before
retiring obsolete raw outputs. Update FINDINGS; record artifact disposition and lost
replay/resume. Reusable references keep the request/source records their authenticated
readers require. Current data/model inputs and recovery/selected states retain their
dependency closure. An ignored path or finished run does not establish disposal readiness.

[Measured qualification](../results/reusable-acceptance-checks/result.md) covers complete
training pauses, exact recovery, both target precisions and reused-reference comparisons.


## Per-slot rounding runtime

The archived `slot_rounding_v1` source edit serves exports that carry `.w1ax.clip_anchor`
([per-slot rounding](execution.md#per-slot-rounding)). The DFlash loader reads the optional F32
key per projection, refuses a nonpositive, nonfinite or non-F32 value or one on a
dynamic-bound projection, and keeps it beside the shared bound; gate and up must still match.
For each feed-forward input the graph passes the anchor bound and the block length
(tokens / sequences in the ubatch; every drafting sequence decodes one contiguous block whose
first row is the anchor). When the last layer keeps only output rows, the anchors are not
among them, and every kept row uses the mask bound. The fixed-bound activation quantizer then
uses the anchor bound on each block's first row and the mask bound elsewhere, with the same
F32 arithmetic. The shared W1AX admission check accepts the two parameters only on a packing
node: the anchor is zero or a finite positive F32 on a fixed-bound node, the block length is zero
or a positive divisor of the row count and is nonzero only with an anchor (zero is the cropped
case), and later parameters stay zero. The CPU reference refuses any node with an anchor rather
than computing it without one. Without the key the original kernels launch unchanged, so drafters
without it, Baseline and the target serve as on the unedited runtime. The edit applies after the
runtime-v8 edits; its runtime must be qualified for identical outputs and draft counts before
its screens are compared with runtime-v8 records.

### Native vocabulary shortlist

The runtime edit `vocabulary_shortlist_v1` lets a plain DFlash drafter score only a fixed
shortlist of vocabulary rows plus every token of the current request (prompt, generated
tokens and the round's anchor), instead of the whole 248,320-row table. The current build
appends it to runtime-v8's edits (runtime-v9: `checkpoint_warm_buffers_v1`,
`device_feature_handoff_v1`, `stop_token_cache_v1`, `kernel_recovered_imma_v1`,
`vocabulary_shortlist_v1`). The target still verifies every draft, so outputs stay exact;
only acceptance and drafting time can change.

The shortlist comes from one of two places, never both (the server refuses the pair):

- the drafter GGUF's `dflash.vocab_shortlist` int32 array (with `.size`, `.mixture` and
  `.rule` provenance keys), written by `vocabulary-variants`;
- `--spec-draft-shortlist FILE`, a sidecar of little-endian int32 token IDs, which lets the
  same shortlist run with Baseline (it scores the target's table). Comparisons declare it
  per arm with `shortlists` ([native comparison](#native-comparison)).

A drafter without the key and a server without the flag run the unchanged v8 code path:
the context holds no shortlist and the graph keeps its original `output` product. With a
shortlist, the server copies the shortlisted rows of the table actually used for scoring
(the drafter's own `output`, or the target's for Baseline) into a contiguous table of the
same type at start-up, plus `--spec-draft-shortlist-request-rows` rows per sequence (default
512) for request tokens outside it, filled as they appear. Each round multiplies only those
rows, writes their logits into a −∞ vector over the whole vocabulary and leaves token
selection unchanged (`top_k(10)` sampler, first candidate). Row products use the same
quantized arithmetic as the full table. A request with more out-of-shortlist tokens than its
rows logs one warning and scores the later ones as absent. On the 60-request screen and
the 120-request panel the most such tokens in one request was 56 against all TRAIN labels.
DFlash2, LiliCorr, DSpark, reduced-vocabulary (`d2t`) and scaled heads are refused.

Selection rule: `vocabulary-variants` builds the shortlist from TRAIN labels only (the
`label_frequencies` reader takes a `corpus-mixture-v1` or `fused-mixture-v1` mixture and
refuses any non-TRAIN record); `size` takes the N most frequent
labels (ties by token ID) or, with `null`, every distinct TRAIN label, which the plan's
group 4 measured as costing no accepted tokens per round when request tokens are added.
The written `shortlist.json` records the mixture, size, coverage and token hash.

Claims must keep two effects apart. The scoring time saved comes from scoring fewer rows,
which Baseline gains the same way (its table is the larger Q6_K one), so compare ours with
the shortlist against Baseline with the same sidecar and Baseline as released, in one panel.

### Shortlist-only vocabulary table

The runtime edit `vocabulary_shortlist_only_v1`, applied after runtime-v9's five edits
(runtime-v10), serves a drafter file that carries only the shortlisted rows of its tied Q4_K
table: `drafter-shortlist-only.gguf` from `vocabulary-variants` (`rows_only`). The file has
the shortlist keys, `dflash.vocab_shortlist.rows_only` true, `.source` (the conversion table
and its GGUF hash) and `.quantizer`, and a `token_embd.shortlist` tensor holding the export's
rows in shortlist order, byte for byte; it has no `output.weight`. The loader places those rows
in host memory with the other input-layer tensors.

At start-up the server allocates one table on the drafter's output device: the shortlisted
rows (copied from the file), the request rows (per sequence, as in runtime-v9) and one input
row per batch token (`n_batch` rows). Scoring multiplies views of the first two parts with the
same graph, shapes, initial request-row padding and selection as runtime-v9 with an embedded
shortlist. A request or input row outside the shortlist is made on demand from the target's
Q6_K `token_embd` row: dequantized with ggml's `to_float` and quantized alone with the runtime's
`ggml_quantize_chunk` (no importance matrix), the call the table quantizer makes. Every input
token, including the mask token and the anchor, is read through a token-to-row map from this
table, so input rows are the Q4_K rows the full-table drafter reads. Before each decode the
server converts any batch token without a row into an input row; this covers the request-row
overflow case, where runtime-v9 logs one warning and stops scoring later out-of-shortlist
tokens: those tokens stay unscored, but their input rows are still exact. The map and the
converted rows persist until a row is reused. The server never holds the full Q4_K table; the
device holds the shortlisted rows once.

A drafter without `dflash.vocab_shortlist.rows_only`, Baseline and the target run the
runtime-v9 code paths; a shortlist-only drafter refuses to decode until its shortlist is
attached and refuses the sidecar flag, DFlash2, LiliCorr, DSpark, reduced vocabularies and
scaled heads as runtime-v9 does. The design depends on every row converting independently of
the others; `vocabulary-variants` proves it for each export (below).

The edit `vocabulary_shortlist_derived_rows_v1`, applied after runtime-v10's six edits
(runtime-v11), also serves `drafter-shortlist-derived.gguf`: the same file without
`token_embd.shortlist`, marked by `dflash.vocab_shortlist.derived_type` (the ggml type of the
rows, Q4_K's 12). At start-up the server converts each shortlisted row from the target's Q6_K
`token_embd` with the on-demand conversion above, one thread, and logs the row count, the
seconds and an FNV-1a 64 hash of the converted rows at warning level, so the line appears at
the comparisons' server verbosity. Everything after that is runtime-v10's
path, and a file that ships its rows runs runtime-v10's code unchanged. A file with the key
and a rows tensor is refused by the loader.

### Lower-bit vocabulary tables

`build-table-quantizer SPEC OUTPUT` compiles `native/quantize-table.cpp` against a runtime
build's ggml headers and `libggml-base` (`table-quantizer-build-v1`: `runtime`, the build's
`result.json`). It converts one K-quantized table into another with the runtime's
`ggml_quantize_chunk`, without an importance matrix, and checks the result with
`ggml_validate_row_data`. An optional last argument sets how many rows each
`ggml_quantize_chunk` call converts (default 4,096; 1 converts each row alone).

`vocabulary-variants SPEC OUTPUT` (`vocabulary-variants-v1`) takes an authenticated W1_M
`export` and writes, under OUTPUT, any of:

- `shortlist`: `{"mixture": TRAIN mixture, "size": N or null}`. Produces `shortlist.i32`
  (the sidecar), `shortlist.json` and `drafter-shortlist.gguf` (the export plus the
  shortlist keys; every tensor unchanged).
- `rows_only` (needs `shortlist`): `source`, `tensor` and `quantizer` as for `tables`.
  First it requires the quantizer to reproduce the export's Q4_K table from the source, both
  in 4,096-row calls and one row per call for every row (`row-independence.json`); any
  difference refuses the output. Then it writes `drafter-shortlist-only.gguf` from the same
  shortlist as `drafter-shortlist.gguf` ([shortlist-only table](#shortlist-only-vocabulary-table))
  and reads back its metadata and every row against the export's table. With
  `"derived": true` it also writes `drafter-shortlist-derived.gguf`, the same file without the
  rows tensor plus `dflash.vocab_shortlist.derived_type`, admitted by the same all-rows proof.
  `result.json` records the export, the shortlist files and the row and table sizes.
- `tables`: `source` (a GGUF), `tensor` (for example `token_embd.weight`), `quantizer` (the
  quantizer build's `result.json`) and `variants`, each a `type` (`Q2_K` or `Q3_K`) and a
  `layout`: `shared` replaces the one tied table used for input rows and scoring;
  `scoring` writes `token_embd.weight` with the export's Q4_K rows, `output.weight` at the
  lower type and `dflash.component.tied` false, which the runtime loads as two tables.

Before writing any table it requires the quantizer to reproduce the export's Q4_K table
byte for byte from the source. Our Q4_K table is exactly the runtime's Q4_K quantization of
the target's Q6_K `token_embd.weight` (verified 2026-11-17), so that tensor is the source
of lower-bit variants. Every output is read back (metadata, tensor types, shapes and payload
hashes), and `result.json` records each table's relative RMS error against the source values.
A variant is a serving change only; whole-drafter acceptance decides it.

## Public release gate

The release gate is defined in
[release-gate-v1.json](../benchmarks/definitions/release-gate-v1.json): SPEED-Bench
qualitative and throughput splits, 60 SWE-rebench OpenHands repositories reserved from TRAIN,
and BFCL v3 tool calls, each at a pinned revision. `prepare-gate` (schema
`release-gate-prepare-v2`) refuses masked SPEED-Bench prompts (resolve them first with
NVIDIA Model-Optimizer's `specdec_bench/prepare_data.py`), and writes `workloads/*.json`
(role `confirmation`, at most 440 tasks per file), `gate-texts.jsonl` for decontamination,
and `gate-exclusions.json` with the reserved repositories and every gate item. Agentic
histories are decontaminated by repository only, because their shared OpenHands boilerplate
would match every trajectory. Comparisons run these files with `tier: gate`, which requires
role `confirmation`, no cached references and, for sampled requests, three seeds at
temperature 0.7 and top-p 0.9 with native verifier qualification.

The v2 preparation takes the same inputs as v1. It alternates the category-sorted
general tasks between two files, giving each 40 prompts per category. It preserves
all 880 tasks and leaves the other files unchanged. Preparation and verdict both
check the definition and eight exact file hashes against the
[frozen roster](../benchmarks/gate_roster.py). The v1 preparation still produces
the original contiguous splits. Earlier verdicts, including the v13 results, remain
historical. A fresh decision requires new runs on v2. Relabeling old results
cannot supply the missing measurements.

Use `gate-verdict SPEC OUTPUT` with `schema` set to `gate-verdict-v4`. Supply the
`definition`, the prepared workload `manifest`, the `candidate` arm name and a
`comparators` map from `stock` and/or `control` to distinct measured arm names.
Use artifact references with `path`, `sha256` and `bytes` for all files.

- Each entry of `results` pairs a `comparison` specification with its native
  `result` file. Include both general splits and reverse the full order of the
  speculative arms between them. Keep target first in each. Preserve the runner's
  `specification.json`, `workload.json`, `gpu.txt`, comparison inputs and each
  session's `command.json`, `measurements.json`, requests and responses.
- Set `drift` to null for a partial verdict. For release, provide the two stock
  arm names as `first` and `second` and a `results` list in the same format,
  one pair per general split. Run only target and the two stock copies, reversing
  the copies between splits. The interval compares earlier against later execution
  on each split, regardless of the names. Adjacent stock slots cannot measure
  every effect of wider session spacing.

The verdict verifies comparison inputs, completed protocols, runtime, GPU, code
identity, sampler qualification, drafter files and serving policies across panels.
It resolves ordered launches to command arguments and model hashes, checks the
saved session row digests and replays request, native response, timing field,
counter and greedy equality checks for every measured row. These records detect
mismatched evidence. They cannot recreate elapsed HTTP time or authenticate a
coordinated rewrite of all records. Target-only and drift outputs are checked.
Every draft session requires measured proposals. Every primary and guardrail task
must appear exactly once per arm and seed, with seed 8101 for greedy requests and 9201, 9202 and 9203 for sampled
requests. The held-out convention is reported separately. [F052](../results/qat-readiness/result.md#evaluation)
records the historical validation gaps.

General pools both files. Against stock Baseline the primary lower bound must
exceed 1.00, every guardrail lower bound must reach 0.97 and at most two may
fall below 1.00. Against the trained control the bounds are 0.97 and 0.95.
Missing required scenarios, unpaired rows, unavailable intervals and invalid
outputs block release. The drift margin is the larger distance from 1.00 to
either endpoint of the complete reversed-order interval. Release requires both
comparators passing and a general lead above measured drift. The verdict lists
outstanding conditions in `missing_for_release`.

## Agentic coding panels

The [agentic definition](../benchmarks/definitions/agentic-coding-v1.json) freezes
six DEV projects: cJSON and Parson (C), inih and rapidcsv (C++), and humanize and
Tomli (Python). Each contributes ten tasks, for sixty total; two fixed tasks per
project form the twelve-task routine slice. The existing four cohorts and their
references retain their definitions. These new panels supplement them.

| Panel | Role and units | Policy |
| --- | --- | --- |
| `agentic-slice` | Level 2, 12 DEV tasks | One greedy pass, two tasks per project |
| `agentic-suite` | Level 3, 60 DEV tasks | One greedy pass; project-group bootstrap |
| `agentic-confirmation` | 15 frozen tasks on Boltons | One-time Q4KM allocation spent on 2026-11-21; see release qualification |

The suite contains bug fixes, small API additions, refactors and test-writing.
Every DEV task has initial and follow-up acceptance checks; preparation requires
broken controls to fail and both known repairs to pass. Regression-test tasks
also run the submitted test against a protected faulty implementation, so an
empty or always-passing test cannot satisfy the check. These are authored,
controlled changes in real libraries, not naturally occurring issue-resolution
traffic. Source excerpts provide relevant longer context; the smallest project
has less context. No padding manufactures length. Task success and failures stay
in the denominator, independently of exact drafter/target trajectory agreement.

New agentic tasks stop at the first assistant content exactly equal to its
immediately preceding assistant content, including tool-call text. This counts
as a failed task even if the final workspace passes. The detection call is retained
in raw responses and native reconciliation, but its tokens, draft proposals,
acceptances and duration are excluded from primary measurements. `loop` records
the excluded call; `raw_wall_seconds` preserves its actual cost. The `by_completion`
summary reports completed and failed tasks separately alongside pooled results.
Existing `live` tasks retain their original stopping and reference protocol.

A live DEV pilot can set `harness: json-tools` on a fixture-backed task to test
a second argument format. It retains the tool schemas, fixture and checks, requires
JSON objects inside the tool-call delimiters, and carries the actual JSON call into
the next turn. Omit that field for the native Qwen tool template. The pilot stays
outside release coverage and protected confirmation.

Difficulty calibration uses only an explicit `calibration: "target-only"`, DEV,
`pilot` specification with the sole arm `target`. Record each revision and its
target-only completion rate; aim for at least about 60% completion while retaining
real coding work. Freeze membership, prompts and checks before comparing drafters.
If that rate cannot be reached without trivial tasks, report the failed calibration
instead of establishing routine references. Calibration panels are not references.
Agentic fixtures normalize random GCC temporary object names in returned diagnostic
text with `stable-compiler-paths-v1`; raw test logs retain the original text.
The `no-python-bytecode-v1` fixture environment suppresses bytecode in child Python
processes. New agentic workspace signatures hash every regular file's raw bytes,
including any binary outputs; legacy live signatures retain their text encoding.
The sandbox process limit counts every process and thread of the user, including the
desktop and concurrent jobs; it is 4096, because 1024 was reachable on the native Linux host.

Task and live-result records carry plain `scenario: "agentic-coding"`, `project`
(the `owner/repository` identity), `style` (`minimal`, `coding`, `tools`) and
`task_kind` fields. `group` is `project:owner/repository`, so related tasks stay
together in paired bootstraps. The suite has twenty tasks per instruction style.
Style is varied across tasks rather than counting the same task three times.
This provides coverage, not a paired estimate of the prefix's causal effect.
There are six independent project groups, not sixty independent repositories;
intervals do not estimate run-to-run timing noise. Close speed calls require
fresh matched repeats. The separate prefix cohort remains available unchanged.

`prepare-project-workflows` schema 2 accepts `role`, authenticated `projects`
(maps of project names to relative source paths and file references), `recipes`
and `provenance`. Recipes use per-file `mutations`, `initial_changes` and
`followup_changes`, protected Python check scripts, prompts and metadata.
Checks may invoke the sandbox's C/C++ compilers. Compiler outputs belong under
`/tmp`, never the final project file tree. For `confirmation`, preparation freezes
recipes and records access but executes no controls; lack of qualification is
explicit in its result. `prepare-panels` schema 2 takes authenticated
`live_definitions` and preserves role and per-task style without creating a
separate request harness. `prepare-checks` schema 2 takes an authenticated full
`live` comparison and exactly twelve `slice_ids`; it preserves task definitions
and writes the suite and slice establishment specifications. All execute through
`live` and use `native-live-v3` reference semantics. Projection of slice references
from a complete valid suite is supported by `record-reference`.

Inputs, controls, source snapshots, provenance and runs live in the main checkout's
`artifacts/benchmarks/agentic-coding-01/`. The source-role
check resolves all 640 + 615 TRAIN session tasks and 750 bank CommitPack rows
back to full source alias sets. Current-name lookup spans 46,412 raw aliases;
reachable-history matching additionally identifies the historical Humanize name
and three Boltons forks in unused raw rows. Their transitively expanded repository
families and upstream commits have zero selected TRAIN matches. The raw source
as a whole is not disjoint; the admitted TRAIN selections are.
All 750 selected
Magicoder seeds are authenticated against their retained seed hashes and prompt
bodies; seeds, problems and solutions plus all 6,000 TRAIN bank requests and
the 750 CommitPack rows' old/new source files are scanned against upstream project
code. The 6,000-row bank contains 750 CommitPack rows, not 6,000 CommitPack rows.
The scan uses
13-token shingles, at least twelve shared shingles and 35% containment in the
smaller set, plus exact matches of at least 25 tokens. No selected project hits.
First-commit dates are recorded; all projects predate the conservative source
cutoff, so dates establish no additional exclusion. Magicoder has no repository
names: absence of these matches is not proof of repository or semantic disjointness.
The target's public pretraining exposure is unknown. No protected evaluation data
is used by this curation.

`context_tokens` records each live call's rendered context size.
`arm_elapsed_seconds` includes loading and warmups, excluding shared panel preflight;
summary `elapsed_seconds`
sums assigned-task wall times including tools. Slice cost projected from suite
rows excludes an independent slice load/warmup. Qualified revision five completes
37/60 tasks on each format and all three arms; the slice completes 5/12 Q4KM and
7/12 NVFP4. All 240 drafter tasks exactly match target-only outputs and workspace
fingerprints. See the [result](../results/agentic-coding-suite/result.md) for
intervals, calibration history and completed/failed strata.

| Format / arm | Full measured arm, minutes | Slice projected raw task cost, minutes |
| --- | ---: | ---: |
| Q4KM / target-only | 12.30 | 2.64 |
| Q4KM / Baseline | 9.28 | 2.02 |
| Q4KM / S4 final | 9.34 | 2.00 |
| NVFP4 / target-only | 13.17 | 3.03 |
| NVFP4 / Baseline | 9.29 | 2.10 |
| NVFP4 / S4 final | 9.22 | 2.09 |

Full-arm costs include startup, warmup and bookkeeping, excluding shared panel
preflight. Slice costs include actual loop-detection cost but are projections
from full evidence, without independent startup/warmup; no standalone slice
runtime was measured. Warmup and remaining arm overhead are recorded separately
in the result. The intended roughly three-minute slice and ten-to-fifteen-minute
suite budgets are met by the measured drafter arms within these timing scopes.

Twelve saved records cover target-only, Baseline and S4 final export `405e326b…`
for both panels and formats. Candidate-only specifications are
`artifacts/benchmarks/agentic-coding-01/candidate-specs/{q4km,nvfp4}-v5-agentic-{slice,suite}.json`.
Copy a specification and replace its candidate model reference for a new state;
keep the three saved controls. Execute it with the maintained `live SPEC OUTPUT`
entry, under the GPU lease and using a fresh absolute main-artifact output path.
The [definition](../benchmarks/definitions/agentic-coding-v1.json) authenticates
these specifications. Existing registry records were not overwritten.
