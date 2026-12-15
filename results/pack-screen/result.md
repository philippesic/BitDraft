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
| llama.cpp | 204.63 / 195.40 | 360.13 / 331.02 | 366.32 / 336.16 | 370.57 / 339.83 | 349.70 / 322.06 |

ReAct reached 76.4% acceptance and 1.119× matched 4-bit decode at depth three.
The 27.3% advantage at depth seven compares two slower configurations.
The same trained ReAct tensors with the general 65k list reached 452.90 tokens/s,
so most of the improvement survived without shrinking the list. Coding reached
57.9% acceptance against 57.7% for matched four-bit. At depth three the
coding pack was 6.0% faster in decode and 5.5% faster including prompt time.
At depths 5, 7, 11 and 15, matched four-bit decoded 282.86, 281.19, 214.71
and 169.46 tokens/s. None beat depth three. On the 250-prompt coding pilot,
the 32k list slightly beat 16k at depth three (367.48 vs 366.32). No completed 1,000-prompt coding shortlist sweep
beyond 16k was found.

## Scope and limitations

The 2026-12-14 audit used saved runs. On 2026-12-15 we ran the five
missing coding control cells after reboot. These are cross-session comparisons
with one pass per configuration and no uncertainty estimate. All 68 drafter cells
report 64/64 exact
against their domain's saved target tokens. The two target cells define references.
The general comparison includes vocabulary changes. The domain 4-bit arm uses
different optimization and export, so these numbers cannot isolate weight precision.
Pack size excludes the shared base. The release gate remains separate.

The new coding control first refused disk admission. After staging the cache and
right-sizing state retention, task 635 failed at 1,365 completed updates when
NVIDIA reported Xid 79 and 154. After an explicit handoff, task 640 started
fresh in runs/llamacpp-1000-retry. The intent and update-zero hashes matched
the failed attempt. The worker recorded 4,000 CUDA optimizer updates and
12,921,409,536 peak allocated bytes. Training and export took 583.72 seconds.
All 320 completions matched the references. No Xids appeared during the retry.

## Decision

Keep the ReAct pack as a research reference. The 85% acceptance and depth-seven
goals both failed. Keep depth three. The small coding gain falls short of the
preflight bar.
Do not increase depth or train another coding arm on this evidence.

## Evidence and reproduction

[All cells](measurements.csv) and [local file hashes](identities.json). Under
`artifacts/phase1-speed-packs/`, run `scripts/verify-summary.py` from the project
root using its full path to recompute rates and check splits. Run `scripts/audit-packs.py`
with the numerical interpreter to check intents, pack and list bytes. The retry used `scripts/retry.sh` and
`scripts/retry-eval.py` with immediate rejection on mismatch. The original
evaluation used `scripts/eval_domain.py`. Both used `runtime-pack/build/bin/llama-server`, Qwen3.5-4B Q4KM,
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

The coding control export, recovery states, failed attempt, writer data,
source, evaluation records, packs and split references remain under
artifacts/phase1-speed-packs. After verification, the retention tool retired
1,000 fused coding feature files (8,257,141,760 bytes) under preflight
section 5. See artifacts/receipts/phase1-coding-cache-20261215/applied.json
and artifacts/apple-serving-02/cache-plan.json. All 7,270 remaining cache
files returned to disk with matching hashes. All 6,175 temporarily compressed
compiler objects were restored and checked. Regenerate fused features before
training replay. Earlier ReAct training payloads and caches are unavailable.
No release file changed.
