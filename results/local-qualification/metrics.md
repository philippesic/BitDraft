# Evaluation integrity for BitDraft 1.3

2026-12-27. CPU checks of the maintained comparison runner and standalone
verdict. The v1 definition, roster, scoring and historical reports are
unchanged. No fresh model evaluation or speed qualification ran here.

## What changed

- Invalid evidence passed when tokenized prompts differed despite equal
  greedy outputs, or when sampled arms saw different prompts. Mismatched
  native token counts, incomplete stops, negative server time and cached
  prefill also passed. Comparison, live, calibration and gate paths now
  check completion receipts. Sampled arms can emit different valid paths.
- A task could contribute multiple independent groups to a paired draw.
  Row validation now checks source group, category, scenario, request
  hash, multiplicity, positive wall time and draft counts. An unequal-size
  test recovers 100 tokens / 5 seconds and 40 accepted / 100 proposed,
  keeping both seeds in each source group.
- A drafter could run before the target in a rotated block. Its saved
  row digest then covered pending correctness flags. Session digests
  now cover the final verified rows. Memory readings use exact launch
  identity. Scenario summaries include stock and named paired controls.
- The greedy trace checker accepted empty, sampled and incorrect-target
  inputs. Exact depth calibration recorded output signatures without
  comparing them. A partial check still accepted divergent survival
  responses on tasks missing from the cost sample or with different caps.
  Both failures reproduced in the test server. Exact calibration now runs
  a supplemental target session for those pairs, compares all signatures
  and rechecks inputs. Extra reference timings stay out of cost estimates.
- A standalone verdict accepted a wrong native round count. It now
  reconciles each speculative session with the cumulative log and
  verifies the frozen stock identity even for control-only drift reports.

## Saved evidence

The CPU replay checked raw responses including warmups. It counted
verification calls after warmup by differencing the cumulative native
accept-call counter. Every proposed and accepted count reconciled.

| Saved panel | Responses | Native verification calls | Derived steps |
|---|---:|---:|---:|
| v14 reduced extra | 305 | 11,642 | 11,724 |
| IQ1_S screen | 970 | 69,460 | 69,845 |

The derived count subtracts requests and accepted drafts from emitted
tokens. It can include ordinary decode steps and miss calls at a stop.
One saved NVFP4 stock response emitted four tokens including EOS and
accepted three drafts in one verification call. The derived count was
zero. New comparison reports distinguish these measures. Complete HTTP
throughput and accepted / proposed remain ratios of totals.

The [1.3 profile](../../docs/evaluation.md#bitdraft-13-target) validated
the pinned NVFP4 model and comparison inputs on disk. The saved target,
stock, release and WSP sessions each mapped all eight listed libraries.
The 11 requests per arm including one warmup matched on tokenized inputs
and greedy signatures. The files came from a separate pilot. This
read-only replay cannot establish 1.3 readiness. Across all three panels,
1,300 measured rows reproduced all 19 arm summaries for request and
token counts, HTTP time, throughput, accepted and proposed totals and
acceptance. All 17 paired speed ratios agreed with the ratio of the
recomputed arm rates to within 1e-12. Fresh target-specific controls,
sampled qualification and a versioned gate remain open.

## Artifact disposition

Read-only inputs under the main checkout's ignored `artifacts/` were
`broad-1227/runtime/reduced/extra/`, `release/onebit-compare/screen/`
and `nvfp4-qualification-1227/greedy/`. No archived inputs or reports
changed. Synthetic regressions live in the portable test suite.
