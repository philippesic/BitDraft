# Domain terms and metrics

## Names

Each name below is a separate identity. Do not relabel one as another.

| Name | Meaning |
| --- | --- |
| W1_M | BitDraft's drafter family: one-bit feed-forward weights (sign and per-row scale), four-bit gate/up inputs, eight-bit down inputs, higher-precision attention and Q4_K vocabulary head. Called HE4 before 2026-12-01; older records, state names (HE4broad) and stored schema values (`he4fresh-index-v1`, `he4-initialization-v1`) keep that name |
| Release drafter | `Qwen3.5-4B-BitDraft-W1_M.gguf`, the published W1_M drafter that passed the frozen release gate ([F042](../FINDINGS.md#f042-does-the-retrained-one-bit-release-beat-baseline-on-the-frozen-public-gate)) |
| DFlash | The block-drafting method and released drafter (`z-lab/Qwen3.5-4B-DFlash`) that W1_M starts from |
| Baseline | The released DFlash drafter as a fixed Q4_K_M GGUF, paired with the selected target |
| Candidate | Specific experimental drafter recipe and checkpoint |
| Incumbent | Best supported experimental candidate; does not replace Baseline |
| Target-only | Selected target running without a drafter |
| 4-bit control | Baseline's own architecture fine-tuned on our TRAIN data with plain feed-forward tables; a control, never a candidate |
| W1A8 | One-bit weights/eight-bit activations in declared components; name the model family |
| DSpark Q4KM | Historical DSpark-era baseline |
| Csmallbroad, B0, foundation | Retained historical states with their own identities |

The release drafter is faster than Baseline in every scenario of the frozen release gate; earlier
development states were not. See [findings](../FINDINGS.md).

## Data roles

Every prompt has one role: train, DEV (development selection), calibration or heldout. heldout24 and every
alias of it are evaluation-only, permanently. They never enter training, calibration,
selection, sampling or conversion. Consumed DEV is selection data, not fresh
confirmation. A prompt with unknown prior training use cannot join a new protected
evaluation set. Details: [data](data.md).

## Metrics

- Complete-request throughput: total emitted tokens divided by total full HTTP
  request wall time. Never a mean of per-request rates.
- Acceptance: total accepted tokens divided by total proposed tokens.
- Round: one target verification of a draft. It proposes at most the draft depth and
  emits its accepted drafts plus one target token. Accepted per round is therefore
  bounded by depth; at depth 3, 50% acceptance is about 1.5 accepted drafts per round.
- Exposure at a position: the number of window visits that cover it. Mean exposure is
  total position visits divided by unique positions. Window passes are total window
  visits divided by unique windows. These are different denominators.

## Clocks

Host-traced draft wall time, GPU event time, server decode wall time, full HTTP request
wall time and training update time measure different scopes. Report each under its own
name and never pool or compare across them. Diagnostic instrumentation changes timing;
keep it separate from clean timing runs. Repetitions estimate timing variation, not
generalization to unseen prompts.

## Comparisons

Match target precision, tokenizer/template, exact prompts and output caps, generation
controls, runtime, draft depth, KV policy and data role. Saved references bind those
identities and raw evidence. Never pool incompatible protocols. Candidate-only checks
verify output/stopping against saved target outputs and compare acceptance with the
fixed baseline and previous leader. Historical timings are descriptive, even on the
same GPU; they do not supply fresh paired speed evidence. A hardware/driver change
requires new controls. Keep failures and unfavorable observations.

## Selection

A valid complete 60-request screen can select a provisional acceptance leader attached
to a durable state/export. A candidate replaces the current leader only when its
accepted/proposed is higher and the lower bound of the paired source-group 95% interval
for its acceptance difference against that leader is above zero. A lead inside that
prompt-sampling interval, an exact tie, or an unavailable interval (a category stratum
with fewer than two source groups) keeps the earlier state; the
[screen resolution note](../results/reusable-acceptance-checks/result.md#screen-resolution-note-2026-11-12)
shows why. With no leader yet, the first valid complete screen becomes the leader. The
new leader records the interval as `resolution`. A leader does not establish better
throughput or application performance. Full-request
selection, live outcomes and the latest recovery checkpoint remain separate. Invalid,
incomplete or nonfinite evaluations cannot select. DEV loss/top1 remain diagnostics;
repeated DEV selection is not unseen confirmation.
An incumbent ranked against saved timings is descriptive. A tiny historical lead does
not establish that training improved speed; close decisions need fresh matched trials.
