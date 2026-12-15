# The ReAct pack helps at the best depth, with a smaller gain on code

The best measured depth remained three. Compared with the general one-bit drafter,
the 54.6 MB overlay improved decode throughput by 11.8% on ReAct and 2.9% on
llama.cpp. Neither domain reached the preflight target of 25%.

## Outcome

Saved single-stream RTX 5080 measurements, 64 greedy prompts per domain. Each cell
shows decode tokens/s followed by tokens/s including prompt processing and HTTP time.
All listed arms peaked at depth three except target-only, which has no draft.

| Workload | Target | General W1_M | 250 prompts, 16k | 1,000 prompts, 16k | Domain 4-bit, 16k |
| --- | ---: | ---: | ---: | ---: | ---: |
| ReAct | 211.66 / 201.61 | 409.05 / 371.57 | 440.66 / 397.21 | 457.42 / 411.07 | 408.86 / 371.37 |
| llama.cpp | 204.63 / 195.40 | 360.13 / 331.02 | 366.32 / 336.16 | 370.57 / 339.83 | Missing |

ReAct reached 76.4% acceptance and 1.119× matched 4-bit decode at depth three.
The 27.3% advantage at depth seven compares two slower configurations.
The same trained ReAct tensors with the general 65k list reached 452.90 tokens/s,
so most of the improvement survived without shrinking the list. Coding reached
57.9% acceptance. On its 250-prompt pilot the 32k list slightly beat 16k at
depth three (367.48 vs 366.32). No completed 1,000-prompt coding shortlist sweep
beyond 16k was found.

## Scope and limitations

2026-12-14 audit of prior local screen records, no new serving run. One pass per
configuration, no uncertainty estimate. All 63 drafter cells report 64/64 exact
against their domain's saved target tokens. The two target cells define references.
The general comparison includes vocabulary changes. The domain 4-bit arm uses
different optimization and export, so these numbers cannot isolate weight precision.
Pack size excludes the shared base. The release gate remains separate.

The new coding control first refused disk admission. After staging the cache and
right-sizing state retention, task 635 failed at 1,365 completed updates when
NVIDIA reported Xid 79 and 154. No export or matched coding timing exists.

## Decision

Keep the ReAct pack as a research reference. The 85% acceptance and depth-seven
goals both failed. Use depth three for the next comparison. Defer more coding
training until the host recovery and matched comparison.

## Evidence and reproduction

[All cells](measurements.csv) and [local file hashes](identities.json). Under
`artifacts/phase1-speed-packs/`, run `scripts/verify-summary.py` from the project
root using its full path to recompute rates and check splits. Run `scripts/audit-packs.py`
with the numerical interpreter to check intents, pack and list bytes. Evaluation uses
`scripts/eval_domain.py`, `runtime-pack/build/bin/llama-server`, Qwen3.5-4B Q4KM,
greedy decoding, consistency 32, two warmups, depths 3/5/7/11/15. Divide predicted
tokens by predicted seconds or measured wall seconds. Hashes identify current
local inputs. Prior server logs do not authenticate the entire executed binary closure.

Each bank contains 1,000 training and 64 evaluation entries. Training and evaluation
shared zero source keys and zero identical message lists within each domain. Coding
used 649 vs 60 files. Both full corpus manifests contain 1,000 train IDs and no eval IDs.
The 1,000-prompt arms used seed 8201, 4,000 additional updates and identical per-domain
4/8/16-slot schedules. Pack training took 11.13 and 12.13 minutes respectively,
excluding capture. Each domain's three packs have identical 92 tensors. The embedded
16k and 32k IDs match the training lists. The saved general overlay witness accepted
90/109 drafts, identical to standalone, versus 6/358 with the broken base alone.
The separate 16k witness logged 16,384 vocabulary entries.

## Artifact disposition

Keep the above local tree with the pack experiment until the matched control is
resolved. Runs, evaluation summaries, witness logs, sources, base and writer inputs
support the comparison. The coding fused cache is restored and SHA-verified on disk.
Only update zero was checkpointed for the failed control. Earlier scripts removed
ReAct fused inputs and completed training payloads, so exact resume is unavailable.
The temporary memory copy is gone. No published files changed.
