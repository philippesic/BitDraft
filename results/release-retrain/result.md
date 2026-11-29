# The retrained one-bit release passes the frozen gate: 1.058× stock Baseline and 1.061× a same-data 4-bit control

The release retrain trained the HE4 drafter for 825,000 updates on 100,000 licence-audited TRAIN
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
  Qwen3.5-4B Q4_K_M and runtime v10. The NVFP4 secondary gate, the target's built-in draft head
  arm, concurrency and other GPUs were not run.
- **Attribution.**
  - The lead over the control isolates the one-bit format and its training. The control has
    Baseline's architecture, the same TRAIN streams, the same start and update count, and the
    same shortlist sidecar.
  - The lead over stock also includes the shortlist and the new TRAIN. Stock ran as released,
    without a sidecar. On runtime v8, Baseline gained 4.4% from a shortlist
    ([release candidate screen](../release-candidate-screen/result.md)). A Baseline-with-sidecar
    arm was not run on the gate.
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
publication still waits on the owner's licence choice and go. Optional follow-ups, not run:

- the Baseline-with-sidecar attribution arm on general;
- the NVFP4 secondary gate;
- the target's built-in draft head arm;
- the clean-install reproduction from an outside checkout.

## Evidence and reproduction

- **Executed source:** `0758bc0a…` for every gate run (frozen copy in
  `gate-run/runs/*/sources`). Runtime v10: `artifacts/shortlist-only-table-01/builds/runtime-v10`
  (`result.json` `b7e096f2…`, server `254b0797…`).
- **Target:** `qwen35-4b-q4km.gguf` `38742092…`. Stock Baseline: `dflash-4b-q4km.gguf`
  `83586a63…`, from `Anbeeld/Qwen3.5-4B-DFlash-GGUF`, a conversion of `z-lab/Qwen3.5-4B-DFlash`.
- **Release file:** `artifacts/rental/shortlist/release-sweep/size-65536/drafter-shortlist-only.gguf`
  `5d1f4e76c35db1643ad6b85d1f0a257b9e50af11f2de81aa550c5a5b5cad84f4` (279.4 MB). It was built from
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
- **Cost:** the rental spent about $49.4 against a $70 cap (Vast.ai RTX 5090, two hosts). The
  control trained locally.

## Artifact disposition

Retained:

- **Gate evidence (387 MB of runs and 7.5 MB of calibrations).** The per-request rows recompute
  every interval.
- **Release file and sidecar.** These are what gets published.
- **Final export and state.** Owner: release. Needed to rebuild the shortlist file or continue
  training, until a published copy and an outside backup exist. Backed up to
  `pstack-2080:~/bitdraft-release-backup-20261127/`, together with the stage-97 state.
- **Control final export.** The gate comparator, needed for attribution follow-ups.

Candidates for retirement after publication, which need the owner's go:

- the candidate's per-stage history in `production-home` (84 GB);
- the control's per-stage states, streams and features in `control-run` (69 GB);
- the regenerable shortlist sweep sizes.

No raw output was retired in this closeout. Earlier retirements during the run are recorded in
`artifacts/receipts/control-disk-retirement-20261125/` and `…-20261127/`.
