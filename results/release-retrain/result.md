# The retrained one-bit release passes the frozen gate at 1.058× stock Baseline, but the shortlist gives Baseline 1.049× of that; it is 1.061× a same-data 4-bit control

The release retrain trained the W1_M drafter for 825,000 updates on 100,000 licence-audited TRAIN
prompts. It started from converted Baseline weights, and the target wrote every response. A 4-bit
control with Baseline's architecture trained on the same token streams. With a 65,536-row
vocabulary shortlist, the one-bit file is 279.4 MB, against Baseline's 381.5 MB. On the frozen
public release gate (RTX 5080, Qwen3.5-4B Q4_K_M, batch one) it passed every rule:

- **Against stock Baseline:** faster on all six gated scenarios. The primary general scenario
  ran at **1.058× (95% 1.055–1.061)**.
- **Against the 4-bit control:** faster on all six. This control was fine-tuned on the same
  data and served with the same shortlist. General ran at **1.061× (1.059–1.062)**.

Session drift, measured by running Baseline against itself, was 0.9996 (0.9991–1.0001), so the
lead is real. Against the control, acceptance is within about one point, so the one-bit lead is
cheaper drafting, not better guesses.

Follow-up runs on the general scenario split the lead over stock:

- **The shortlist alone:** Baseline served with the same shortlist is 1.049× stock.
- **Against that shortlisted Baseline:** the release is only **1.009× (1.006–1.012)**. The new
  TRAIN lowered acceptance on SPEED-Bench by about 5 points for both retrained drafters, which
  cancels most of the one-bit format's cost saving there.
- **Other comparisons:** the release is 1.118× the target's built-in draft head, and 1.061× stock
  with the NVFP4 target.
- **Clean install:** a fresh clone and a build from the published runtime source reproduced the
  gate's tool-call outputs byte for byte, at the same speed.

## Outcome

### Release gate

Fresh four-arm runs on 2026-11-28 (target only, stock Baseline, the release file, the 4-bit
control), runtime v10, exact verification. Every arm ran at its calibrated depth, which was 3 for
all three drafters. The table gives speed ratios of the release file as generated tokens over
summed request seconds, with paired source-group bootstrap 95% intervals (2,000 draws, category
strata) from `gate-verdict` v2.

| Scenario (role, units) | vs stock Baseline | vs 4-bit control | Acceptance: release / stock / control (%) |
| --- | --- | --- | --- |
| General (primary, 880) | **1.058 (1.055–1.061)** | **1.061 (1.059–1.062)** | 52.1 / 57.2 / 52.2 |
| Thinking-on (guardrail, 320) | 1.080 (1.077–1.082) | 1.072 (1.070–1.073) | 70.1 / 73.9 / 69.1 |
| Sampled (guardrail, 242 × 3 seeds) | 1.042 (1.039–1.045) | 1.043 (1.041–1.044) | 46.8 / 51.6 / 47.0 |
| Long input (guardrail, 180) | 1.021 (1.017–1.026) | 1.031 (1.028–1.034) | 49.5 / 52.9 / 48.5 |
| Agentic replay (guardrail, 60 repositories) | 1.083 (1.075–1.091) | 1.011 (1.006–1.017) | 76.3 / 51.5 / 74.0 |
| Tool calls (guardrail, 120) | 1.271 (1.241–1.303) | 1.047 (1.043–1.051) | 87.1 / 63.6 / 87.0 |
| Held-out ReAct convention (reported, 120) | 1.068 (1.052–1.079) | 1.053 (1.048–1.058) | 67.8 / 72.5 / 68.4 |

Acceptance differences against stock: −3.4 to −5.1 points on the SPEED-Bench scenarios (general,
thinking-on, sampled, long input), +24.8 on agentic replay and +23.5 on tool calls. Against the
control: −0.6 to +2.2 points. Every greedy output matched target only, and sampled outputs ran
under the qualified verifier (`verifier-v10`). Release rules:

- **Against stock:** general lower bound above 1.00; every guardrail at least 0.97, at most two
  below 1.00. Passed, with no guardrail below 1.00.
- **Against the control:** general at least 0.97 and every guardrail at least 0.95. Passed.

The general lead of 5.8% exceeds the drift margin of 0.09%, and `missing_for_release` is empty.

General by SPEED-Bench category (point ratios from the per-request rows; categories are
descriptive): against stock, 1.041 (writing) to 1.133 (multilingual); against the control, 1.048
(multilingual) to 1.071 (math). Multilingual acceptance is 47.4% for the release file, 46.2%
for stock and 48.6% for the control: the 65,536-row shortlist costs no multilingual speed. In
every arm, 245 of 880 general requests reached the 1,024-token cap.

Calibrated serving gain over target only: stock 1.471×, release 1.498×, control 1.358×.

### Follow-up measurements (2026-11-29)

Same runtime, GPU and protocol as the gate, depth 3 for every drafting arm, all outputs exact.

**Attribution on general (880).** Five arms in one session: target only, stock, stock with the
release's `shortlist.i32` sidecar, the release file, and the target's built-in draft head
(`draft-mtp`, the target file named as drafter, no shortlist). Paired 95% intervals:

| Comparison | Speed ratio | Acceptance difference (points) |
| --- | --- | --- |
| Stock with shortlist / stock | 1.049 (1.049–1.050) | −0.1 |
| Release / stock (repeat of the gate) | 1.058 (1.056–1.062) | −5.1 |
| **Release / stock with shortlist** | **1.009 (1.006–1.012)** | −4.9 |
| Built-in head / stock | 0.947 (0.943–0.951) | +3.3 |
| Release / built-in head | 1.118 (1.113–1.122) | −8.4 |

Throughput (tokens/s) and acceptance:

| Arm | Tokens/s | Acceptance |
| --- | ---: | ---: |
| Target only | 205.7 | — |
| Stock | 322.1 | 57.2% |
| Stock with shortlist | 338.0 | 57.1% |
| Release | 341.0 | 52.1% |
| Built-in head | 305.0 | 60.5% |

The shortlist is a runtime feature any DFlash file can use. On general requests it supplies
about 4.9 of the release's 5.8 points over stock; the remaining 0.9 is the one-bit file net of
its lower acceptance. Attribution was measured on general only; on tool calls and agentic
replay, where the new TRAIN raised acceptance by 23–25 points, stock with a shortlist was not run.

**Standard 1-bit quantization (`IQ1_S`), full gate.** The released DFlash BF16 drafter was
quantized by llama.cpp (`llama-quantize`, built from the release runtime source) to `IQ1_S`,
145 MB: 31 tensors `IQ1_S`, 6 `IQ2_XXS` and 6 Q4_K. It used an importance matrix of mean squared
inputs per column. Those came from 64 TRAIN sequences × 8 windows of `train-final-02-fused`
(no DEV, gate or protected data), recorded through the plain Baseline model
(`artifacts/release/onebit-compare/imatrix.py`). The `fc` input layer has no recorded inputs
in fused data and used uniform importance. `calibrate-depth` chose depth 3 (gain 1.291 over
target only). Three arms on all eight gate workloads (target, release, `IQ1_S`), 2026-11-29,
all outputs exact:

| Scenario | Release / `IQ1_S` (95%) | `IQ1_S` / target (95%) | Acceptance release / `IQ1_S` |
| --- | --- | --- | --- |
| General (880) | 1.201 (1.197–1.205) | 1.383 (1.368–1.399) | 52.1 / 47.0 |
| Thinking-on (320) | 1.206 (1.202–1.209) | 1.652 (1.635–1.670) | 70.1 / 63.6 |
| Sampled (242 × 3) | 1.138 (1.135–1.141) | 1.237 (1.219–1.257) | 46.8 / 42.9 |
| Long input (180) | 1.159 (1.147–1.170) | 1.152 (1.132–1.172) | 49.5 / 38.2 |
| Agentic replay (60) | 1.164 (1.154–1.176) | 1.028 (0.978–1.083) | 76.3 / 34.7 |
| Tool calls (120) | 1.448 (1.402–1.495) | 1.359 (1.305–1.419) | 87.1 / 50.2 |
| Held-out ReAct (120) | 1.172 (1.155–1.185) | 1.603 (1.577–1.626) | 67.8 / 63.2 |

The release's own throughput repeated across sessions (general 341.0 tokens/s, as in the
attribution run). DEV screen, uniform importance and depth 3, 96 requests (speed against stock
Baseline):

| File | Size | Speed | Acceptance |
| --- | ---: | ---: | ---: |
| `Q1_0` | 100 MB | 0.50 | 1.6% |
| `TQ1_0` | 145 MB | 0.15 | 1.6% |
| `IQ1_S` | 145 MB | 0.65 | 16.8% |
| `IQ1_M` | 158 MB | 0.68 | 21.3% |
| `IQ2_XXS` | 179 MB | 0.78 | 32.4% |
| Q4_K_M with feed-forward `Q1_0` | 190 MB | 0.56 | 7.3% |
| Q4_K_M with feed-forward `TQ1_0` | 220 MB | 0.32 | 10.9% |

Target only ran at 0.72 and the release at 1.078 in the same screen. Real importance raised
`IQ1_S` from 16.8% to 47.0% acceptance on general requests. This post-training quantization
is not a trained one-bit drafter: the retained feature screen showed that `Q1_0`'s
one-scale-per-128 layout, trained, gave no gain over row scales.

**NVFP4 target, general (880).** Target only 214.7 tokens/s, stock 335.7 (57.3%), release 356.2
(52.2%). Release / stock: **1.061 (1.058–1.065)**. Every output matched target only. The release
file was trained on Q4_K_M features; this is the definition's secondary target, run on general
only.

**Clean install.** `artifacts/release/clean-install/build.sh`:

1. Clones the public repository (commit `12624741`).
2. Unpacks the staged runtime tarball (`3b01f1ab…`).
3. Builds it with stock CUDA 13.1 and no extra include directory, following `release/RUNTIME.md`.
   The build took 2.5 minutes.

`artifacts/release/serving/measure.py replay` then served the gate's 120 tool-call requests
again on the fresh binary:

| Arm | Identical outputs | Tokens/s (gate: target 186, release 366) | Acceptance |
| --- | --- | ---: | ---: |
| Target only | 120 / 120 | 186.0 | — |
| Release | 120 / 120 | 365.9 | 87.07% |

**Serving (`measure.py serving`).** Gate server arguments, one slot, 20 general requests,
streamed. These figures are descriptive:

| Arm | Start, cold page cache | Start, warm | GPU memory after requests | Median time to first token | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Target only | 1.27 s | 0.57 s | 4,214 MiB | 26.6 ms | 208 |
| Stock | 1.51 s | 0.83 s | 6,000 MiB | 28.0 ms | 406 |
| Release | 1.51 s | 0.83 s | 5,936 MiB | 28.0 ms | 422 |

The servers ran with `--no-warmup`. The streamed chunk gap is not a per-token latency for
drafting arms, because each round's accepted tokens arrive together. Average time per token is
4.8 ms (target), 2.46 ms (stock) and 2.37 ms (release).

### Public route check (2026-12-02)

`artifacts/release/public-route/run.sh` cloned the published runtime branch
(`bitdraft-runtime-v10`, commit `65053b3c5`) from GitHub, built it with the documented commands
(3 minutes), and served the quick-start command (`-np 1`, depth 3) on 40 general prompts (gate
`general-0`, round-robin over categories), one arm at a time. Unsloth's current Q4_K_M target is
`00fe7986…`; the measured target is `38742092…`.

| Arm (40 prompts unless noted) | Tokens/s | Acceptance | Identical to target alone |
| --- | ---: | ---: | ---: |
| Current target only, setting on | 206.2 | — | — |
| Current target, DFlash, setting on | 349.6 | 60.8% | 40 / 40 |
| Current target, W1_M, setting on | 359.6 | 55.6% | 40 / 40 |
| Current target, W1_M, setting off | 382.8 | 55.7% | 11 / 40 (target also off) |
| Current target only, setting off | 212.2 | — | 8 / 40 against setting on |
| Measured target, DFlash, setting on | 356.5 | 62.5% | 10 / 10 |
| Measured target, W1_M, setting on | 369.1 | 57.7% | 10 / 10 |
| Measured target, 4-bit control with shortlist (10 prompts) | 349.4 | 55.7% | 10 / 10 |

- The published route builds and serves; with `GGML_CUDA_DECODE_CONSISTENT=32` every drafter's
  greedy output equals target only on both targets.
- W1_M against DFlash on these prompts: 1.029 with the current target, 1.035 with the measured
  one. One arm order and 40 prompts, so no interval; the gate's 1.058 is the claim.
- Without the setting, most 1,024-token responses differ somewhere from target only, and target
  only itself changes in 32 of 40. W1_M ran 6.5% faster without it and no request stalled
  (longest 3.3 s), unlike the earlier runtime in
  decode consistency (`../cuda-decode-consistency-cost/result.md` in `archive/pre-cleanup`).
- The published control file and shortlist load with the documented command.

### Training and selection screens

DEV screens, candidate-only against saved runtime-v10 references. Acceptance in %: greedy
screen (60) / sampled screen / agentic / tool-call strata of the 120-request panel.

| Updates | One-bit candidate | 4-bit control |
| ---: | --- | --- |
| 264,000 | 51.4 / 48.4 / 64.8 / 59.7 | 57.8 / 54.4 / 71.2 / 64.2 |
| 528,000 | 55.1 / 52.5 / 69.4 / 62.8 | 57.7 / 54.9 / 72.6 / 64.2 |
| 825,000 (final, full vocabulary) | 59.3 / 56.0 / 75.8 / 66.5 | 59.0 / 55.8 / 70.6 / 64.8 |

- **Candidate:** started about 6 points behind the control and was still rising at the end.
- **Control:** gained little from 264,000 to 528,000. It did not meet the plateau rule, because
  the agentic stratum was not flat and the next doubling exceeded the 825,000 ceiling. The owner
  accepted it on 2026-11-27 as the fine-tuned comparator, to be reported as not fully
  plateaued.

Shortlist sweep from all 65,148,253 TRAIN labels (175,406 distinct). The full table is in the
task history. Release-file screens, acceptance greedy / sampled / agentic / tool / panel, then
speed vs Baseline on screen / sampled / panel:

| Rows | Coverage | Rows-only file | Acceptance | Speed |
| ---: | ---: | ---: | --- | --- |
| 49,152 | 98.0% | ~255 MB | 58.9 / 55.6 / 75.5 / 66.2 / 56.4 | 1.075 / 1.062 / 1.082 |
| **65,536** | 98.85% | 279.4 MB | 59.1 / 55.9 / 75.8 / 66.3 / 56.6 | 1.076 / 1.063 / 1.082 |
| 98,304 | 99.61% | 326.7 MB | 59.3 / 56.0 / 75.8 / 66.5 / 56.7 | 1.073 / 1.062 / 1.080 |

The 65,536-row file was chosen. It is within 0.2 points of the full vocabulary, has the same
speed as the other sizes and is 26.7% smaller than Baseline.

## Scope and limitations

- **Hardware and target.** The claims cover batch-one request workloads on one RTX 5080 with
  Qwen3.5-4B Q4_K_M and runtime v10. NVFP4 and the built-in draft head ran on general only, the
  head at depth 3, which is not calibrated for it. Concurrency and other GPUs were not run.
- **Attribution.**
  - The lead over the control isolates the one-bit format and its training. The control has
    Baseline's architecture, the same TRAIN streams, the same start and update count, and the
    same shortlist sidecar.
  - The lead over stock also includes the shortlist and the new TRAIN. Stock ran as released,
    without a sidecar. On general, the shortlist alone gives stock 1.049×, and the release is
    1.009× stock with the shortlist (follow-up above). Other scenarios have no shortlisted-stock
    arm.
- **Training mismatches.**
  - The control trained on the same token streams but replayed features on the 5080, while the
    candidate replayed on the rented 5090. Measured label differences were 1.67%, with no
    material acceptance difference.
  - The control trains with a constant step after warm-up; the candidate uses a cosine
    schedule.
  - The control did not reach its plateau rule.
- **Calibration.**
  - Depth calibration used the DEV panel workload, and the control was calibrated without its
    sidecar, because calibration has no shortlist field.
  - The first stock and candidate calibrations overlapped a CPU check. They were rerun clean
    with the same depths and kept in `calibration-disturbed/`.
- **Gate use.** The gate is evaluation-only, run once on frozen finalists. Its prompts never
  entered TRAIN, calibration or selection.
- **Correctness of answers.** Responses inherit the target's behaviour. The gate checks
  exactness against target only, not answer correctness.

## Decision

Retain: this is the release file. Decided by the frozen gate (owner-approved 2026-11-23);
publication still waits on the owner's licence choice and go. Claims against the released
DFlash file must say that most of the general lead comes from the shortlist, which Baseline can
also use. The same-data 4-bit control is the comparison that isolates one bit. The follow-ups ran
on 2026-11-29; NVFP4 on the other gate scenarios remains unmeasured.

## Evidence and reproduction

- **Executed source:** `0758bc0a…` for every gate run (frozen copy in
  `gate-run/runs/*/sources`). Runtime v10: `artifacts/shortlist-only-table-01/builds/runtime-v10`
  (`result.json` `b7e096f2…`, server `254b0797…`).
- **Target:** `qwen35-4b-q4km.gguf` `38742092…`. Stock Baseline: `dflash-4b-q4km.gguf`
  `83586a63…`, from `Anbeeld/Qwen3.5-4B-DFlash-GGUF`, a conversion of `z-lab/Qwen3.5-4B-DFlash`.
- **Release file:** `artifacts/rental/shortlist/release-sweep/size-65536/drafter-shortlist-only.gguf`
  `5d1f4e76c35db1643ad6b85d1f0a257b9e50af11f2de81aa550c5a5b5cad84f4` (279.4 MB), published as
  `Qwen3.5-4B-BitDraft-W1_M.gguf`. It was built from
  the final export `53c55269…` with `vocabulary-variants`; the sidecar `shortlist.i32` is
  `578d3019…`.
- **Training:** final state `c43b5477…` (`artifacts/rental/production-home/current`;
  `production.json`). The 4-bit control's final export is `acfb6351…`
  (`artifacts/rental/control-run/stage-0099`; `control.json`).
- **Gate files:** in `artifacts/benchmarks/release-gate-01/gate-run/`.
  - Definition: `benchmarks/definitions/release-gate-v1.json` `92eb558c…`.
  - Workload manifest: `gate-v2/result.json` `2438015b…`.
  - Verdict: `verdict/verdict.json` `8442f02f…`, from specification `verdict.json` `1cd6e375…`.
  - Merged drift rows: `drift-general.json` `61655076…`.
  - Calibrations: stock `effd1af5…`, candidate `54f9e311…`, control `fdb9bad5…`.
- **Reproduce:** `python3 gate-run/build_specs.py` (specs from the calibrations), then
  `bash gate-run/run_gate.sh`, which runs `benchmarks compare` per workload, then
  `verdict_spec.py` and `benchmarks gate-verdict`. Calibrate first with `gate-run/calibrate.sh`
  (`benchmarks calibrate-depth`). Wall time was 8.3 hours on the RTX 5080.
- **Follow-ups (same executed source `0758bc0a…`):** specs from `gate-run/build_followups.py`,
  run by `gate-run/followups.sh`. Results: `runs/attribution-general-{0,1}/result.json`
  (`bccaa931…`, `8c05dfb9…`) and `runs/nvfp4-general-{0,1}/result.json` (`8e758068…`,
  `423692ed…`). Paired summary: `gate-run/followups-summary.txt`. Clean install and serving:
  `artifacts/release/clean-install/build.sh` and `artifacts/release/serving/measure.py`, with
  `replay/replay.json` (`ac86e741…`) and `serving/serving.json` (`fbf09444…`). NVFP4 target:
  `qwen35-4b-nvfp4.gguf` `5447bdb8…`.
- **`IQ1_S` comparison:** specs from `gate-run/build_iq1s.py`, runner `gate-run/run_iq1s.sh`.
  Results are in `runs/iq1s-*/result.json`, the summary in `gate-run/iq1s-summary.txt`, and the
  calibration in `calibration/iq1s/`. Files and importance matrix are in
  `artifacts/release/onebit-compare/` (`train-final-02.imatrix` with its `.json` summary,
  `models/`, the DEV screen in `screen/`). `IQ1_S` file `157f8a56…`, importance matrix
  `67b9370e…`.
- **Cost:** the rental spent about $49.4 against a $70 cap (Vast.ai RTX 5090, two hosts). The
  control trained locally.

## Artifact disposition

Retained:

- **Gate and follow-up evidence (about 520 MB of runs and 7.5 MB of calibrations).** The
  per-request rows recompute every interval.
- **Clean-install script and logs.** The checkout, extracted runtime and build (449 MB) were
  deleted on 2026-12-02 after publication; `build.sh` rebuilds them from the published files.
- **Public route check.** Scripts, logs and per-request outputs (`arm-*.json`) kept; the
  runtime clone and build and the downloaded Unsloth target were deleted after this record
  (rebuildable and re-downloadable).
- **Release file and sidecar.** These are what gets published.
- **Final export and state.** Owner: release. Needed to rebuild the shortlist file or continue
  training, until a published copy and an outside backup exist. Backed up to
  `pstack-2080:~/bitdraft-release-backup-20261127/`, together with the stage-97 state.
- **Control final export.** The gate comparator, needed for attribution follow-ups.

Kept after publication by the owner's decision (2026-12-02, "for now"); retiring them needs the
owner's go:

- the candidate's per-stage history in `production-home` (84 GB);
- the control's per-stage states, streams and features in `control-run` (69 GB);
- the regenerable shortlist sweep sizes.

Published 2026-12-02: [Hugging Face](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF)
(public, files match `SHA256SUMS`, including the control export in `control/`) and the GitHub
[`v1.0.0` Release](https://github.com/philippesic/BitDraft/releases/tag/v1.0.0).

No raw output was retired in this closeout. Earlier retirements during the run are recorded in
`artifacts/receipts/control-disk-retirement-20261125/` and `…-20261127/`.
