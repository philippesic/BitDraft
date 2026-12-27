# Native multi-slot greedy correctness

December 27, 2026, RTX 5080. All 222 short Q4_K_M pairs at two, four
and eight slots matched the single-slot reference in the isolated
build. The candidate evaluates each prompt separately and keeps
verification batched. It combines separate KV streams with vector
attention for small multi-stream decode. The changes are opt-in.

## Reproduction

Local v14 reference `1bdbc810`, Q4_K_M `00fe7986`, WSP 65K `991b1423`,
depth three, F16 KV, 32K total context, batch and microbatch 512,
decode consistency 32, cache RAM zero, no prompt reuse. The pinned
[reproducer](result.md#local-v14) matched all 15 B1 pairs and the earlier
target. With four slots and unified KV, 5/8 simultaneous independent
requests and 1/20 grouped entries diverged. Repeating the four independent
requests changed all four target-only responses and three speculative
responses. All four isolated target and draft pairs matched each other, yet
three differed from true B1. Separate KV alone left 6/8 independent
mismatches. All 12 grouped pairs in that control agreed with each other
and all 12 disagreed with B1.

## Where the outputs split

* Independent arrivals mixed generation and prompt rows. In one traced
  wave, prompt 8's 38 + 4 tokens entered views of 118 + 13 rows on the
  target and 152 + 16 with the drafter. Its first output logits already
  differed. The isolated views keep the B1 boundaries even when another
  slot is decoding or filling a full 512-row chunk.
* On grouped prompt 17, both arms used 152 + 16 prefill rows and the
  first five output-logit fingerprints matched. With unified KV, positions
  42–46 occupied rows 169, 173, 177, 181, 185 in target-only and 172,
  173, 178, 184, 191 with verification. The sixth logit row differed.
  At prediction 33, with 32 identical tokens, target-only favored 2957
  over 4284 by 0.042. Verification favored 4284 by 0.074 and matched B1.
  This is consistent with layout-sensitive attention arithmetic. The
  trace does not isolate an individual floating-point operation.
* The existing CUDA consistency rule only forced vector attention on one
  stream. The separate-stream control still dispatched MMA for multi-slot
  decode. The candidate extends the vector choice to 256-wide F16 KV
  with total query rows within the consistency limit.

Eight traced requests per configuration used the same four-prompt
submission and four independent clients. Arrival order can vary. The table
counts disagreements.

| KV and changes | Target vs B1 | Draft arm vs B1 | Between arms |
|---|---:|---:|---:|
| Unified, isolated prefill | 7 | 6 | 6 |
| Separate, isolated prefill | 5 | 5 | 1 |
| Separate, vector decode | 4 | 4 | 2 |
| Separate, both | 0 | 0 | 0 |

The additional KV probe repeated the original four-slot schedule. With
the candidate, all 32 pairs used matching stream and row coordinates,
including a contiguous 42–46 for prompt 17. Across 3,072 predictions
the two arms and B1 matched on all raw logit row fingerprints. This
checks the last evaluation at each emitted position, after discarding
rejected suffixes. Including warmup, none of 1,299 verification steps
replayed a full checkpoint. All 970 recurrent snapshot
selections were consumed at the requested depth (227 one-token, 331
two-token and 412 three-token). All 1,283 continuing steps ended at
the expected position. No rollback code change was required.

## HTTP checks

Independent clients used fixed slot IDs and a start barrier. Grouped
requests used a single HTTP submission. The untraced 96-token panel used 16
synthetic prompts, repeats, reordered groups and mixed prompt lengths.
Each entry was checked against fresh single-slot target output on token
IDs, text and stop fields, as well as against the paired target.

| Q4_K_M slots | Isolated | Independent | Grouped entries | Mismatches | Accepted / proposed |
|---|---:|---:|---:|---:|---:|
| 2 | 2 | 20 | 28 | 0 | 2,609 / 6,264 |
| 4 | 4 | 24 | 40 | 0 | 3,671 / 8,188 |
| 8 | 8 | 32 | 64 | 0 | 5,659 / 12,396 |

All 222 pairs also reproduced the B1 draft counts per request. Separate
traces recorded 70, 164 and 61 full-width verification microbatches
respectively, with four rows per sequence including the sampled token.
Packed WSP, binary FFN and compact shortlist markers appeared with the
draft only. The effective context per slot was 16K, 8K and 4K.

Sixteen more four-slot pairs mixed 42, 658, 2,158 and 5,189 input
tokens at cap 48. All matched the corresponding B1 responses and
draft counts. A traced test then reused four slots as clients finished
at different caps (16–96), reversing the slot assignments on repeat.
All 24 requests matched B1 through 768 emitted positions and the
candidate consumed all 208 recurrent rollback selections.

With both switches on at B1 all 15 original Q4_K_M responses and
draft counts matched, including the long prompts and two expected
shortlist overflow warnings. On the [verified NVFP4 target](nvfp4.md)
`5447bdb8`, six B1 pairs and all 16 four-slot entries (eight independent
and eight grouped, two waves each) matched against NVFP4 B1. The
four-slot draft reproduced the B1 counts per prompt and accepted
946 of 1,700 proposals. These are the same short synthetic inputs
used for diagnosis with Q4_K_M.

## Scope

Keep using B1 for official comparisons. The local candidate requires
`--no-kv-unified`, `BITDRAFT_PREFILL=1` and `BITDRAFT_VECTOR=1` with the
settings above. It trades shared KV capacity and batched prompt work
for reproducibility. No speed claim. This checks greedy nonstreaming
text completions on one GPU. Prompt reuse, overload, cancellation,
sampling, other model families and decode wider than 32 total rows
remain untested. No production or shared runtime changed.

## Artifact disposition

Philip owns `artifacts/batch-fix-1227/`. Retain its independent source
clone, binaries, `runtime.patch` (SHA-256 prefix `3f1f5af4`),
`runtime.sha`, `evidence.sha256`, `kvtrace/`, all control and candidate logs and HTTP
signatures through the next runtime decision. The same changes are
split into `serving.patch` and `diagnostics.patch` with an exact
source round-trip. Tests used the combined build, with tracing off
unless indicated. Keep the original v14 builds, models and prompt pins.
The local README lists the jobwatch commands. Recheck in that directory
with `python3 controls.py`, `python3 placement.py traceKU traceKPV`
and `python3 audit.py`. Nothing retired or published.
