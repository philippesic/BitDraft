# Keep single-slot evaluation and the current WSP weights

December 26–27, 2026. The best follow-ups are exact FFN tiling and the
cache correctness fixes. Smaller weights cost specialist acceptance. For
distribution, ordinary lossless compression gets close to the size of a
target-bound package with less coupling.

These are local screens on one RTX 5080 with v14 (`76617d22`), Q4_K_M
target `00fe7986`, derived WSP 65K `991b1423`, depth three, cache RAM zero
and decode consistency 32 except the explicit default-dispatch test.
Changes stayed in an isolated build. No production settings changed.

## Which package is worth carrying?

Six identical tokenizer fields account for 10,933,276 bytes. A 614-byte
binding retained the draft overrides, mask, template and ordered shortlist.
The prototype reconstructed the entire GGUF byte for byte. Wrong target,
truncation, corruption, key substitution and a changed binding failed.
Verification and restoration took 1.12–1.16 s, mostly hashing the target.
It requires the matching target and leaves runtime residency unchanged.

| Distribution bytes in decimal MB | Standalone | Bound to target | Saved |
| --- | ---: | ---: | ---: |
| Raw | 130.71 | 119.78 | 10.93 |
| zstd 3 | 122.46 | 119.33 | 3.13 |
| zstd 19 | 121.47 | 119.05 | 2.42 |

The following reductions used TRAIN material for fitting. Tap removal used
raw features with a refit. Q and K trials changed precision in selected
layers. These are exploratory distribution sizes including shared fields
by reference. They require unpacking before serving.

Two runs used the same 60 DEV families at cap 128 with a fresh target and
WSP control. The repeated controls matched requests, outputs and counts
in reversed speculative order. All 660 speculative responses across both
runs matched their targets on tokens, text and stopping. Every draft
launched the packed WSP and binary kernels. Each alternative ran once.
Acceptance is summed accepted over summed proposed tokens. Changes are
percentage points against WSP. The specialist aggregate is a diagnostic.

| Candidate | MB | General (48) | Specialist (12) |
| --- | ---: | ---: | ---: |
| Original | 119.78 | 46.17% | 76.59% |
| Binary Q 0–2 | 115.85 | −0.01 | −1.28 |
| Six taps | 117.72 | −0.15 | −1.84 |
| Binary K 0–2 | 118.79 | −0.94 | −1.69 |
| Binary Q 0–5 | 111.91 | −0.80 | −3.25 |
| Four taps | 115.66 | −1.17 | −3.33 |
| Q/K 0–2 and six taps | 112.80 | −1.18 | −4.39 |
| Six taps, refit scale and offset | 117.72 | −0.37 | −1.36 |
| Binary Q/K 0 | 118.14 | −1.15 | −0.58 |
| Q/K 0 and refitted six taps | 116.08 | −1.25 | −2.83 |

Paired category-stratified bootstrap, 20,000 draws. All six original
specialist intervals excluded zero after adjustment within that family.
Q 0–2 had a marginal general interval of −0.56 to +0.51 points.
Its specialist loss concentrated on four agentic prompts (−3.97 points).
The stronger refit improved projection error but still lost acceptance.
Keep these as possible retraining questions. No speed clearance follows.

## Which runtime measurements survive?

With normal checkpoints all 30 measured B1 requests in each of the original,
patched and smaller-cache builds matched target-only, including counts
between drafts. Complete-request tokens per summed HTTP second changed by
−0.86% and −0.65% on short requests in opposite orders for the instrumented
patch, −0.21% and −0.08% on long. A 512-row cache saved 8 MiB in one B1
snapshot. It overflowed more often under pressure. Disabling context
checkpoints changed 14/30 target outputs. Keep normal serving checkpoints
separate from checkpoint-free generation of training data.

At eight server slots the target alone changed 61/84 short outputs across
orders. The patched draft differed from the matched target on 124/168
short requests across widths 2, 3, 4, 5, 6 and 8. Ten additional sessions
used matched 42-token prompts and controlled slot IDs. Counts below are
greedy mismatches versus target with the same configuration.

| Four slots | Four HTTP clients | One four-prompt submission |
| --- | ---: | ---: |
| Unified KV | 7/8 | 1/20 |
| Unified KV, continuous batching off | 8/8 | 1/20 |
| As above, default dispatch | 7/8 | 18/20 |
| Separate KV, continuous batching off | 4/8 | 4/20 |

Repeated joint batches were stable within each server. For both unified
consistency-32 trials, the altered batch diverged at zero-based token 32
of one changed prompt. Original and reversed batches matched. With four
slots even serial target requests differed from true B1 on 3/4 prompts.
Do not claim a concurrency speedup or infer leakage. First match prefill
and verification batches and trace the first divergent logits and rollback.

## Standalone candidates

- The old row cache silently lost one of 2,049 distinct IDs and coupled
  recency across sequences. Against an independent per-sequence oracle,
  57,180 membership mismatches fell to zero in 250,765 checks. Wrong mask
  entries fell from 1,662 to zero in 580,608. The patch rejects oversized
  pinned batches before mutation and warns on history eviction. Pathological
  native fallback still needs testing.
- Synchronizing the warp before lane-zero spike correction gave exact scalar
  agreement for 283,115,520 half values on 18 real Q/K/V matrices with
  three poisoned fills. This does not measure the original race frequency.
- Widening both integer FFN stages from 8 to 16 positions preserved tested
  codes, sums, dots and outputs across six layers. Median time fell from
  264.45 to 209.59 μs at 16 positions and 515.93 to 405.00 at 32.
- Four-row GPU top-1 plus readback took 22.24 μs vs 78.50 μs for raw
  transfer and 152.05 with host reduction. All 192 test rows matched,
  including 51 fallbacks. B1 traces saw 588 four-row transfers out of 616
  per order including warm-up. Check policy eligibility before integration.
- At 12 positions Q/O summed medians were 527.4 μs packed, 406.3 for an
  exact tile and 293.8 expanded. K/V gave 173.8, 137.2 and 148.6.
  Expansion changed arithmetic (maximum relative L2 0.0302%). Keep the
  current cutoff pending exact serving checks. None of the kernel numbers
  establish an HTTP gain.

## Artifact disposition

Philip owns `artifacts/broad-1227/runtime/`. Retain the copied source,
patch, binaries, calibration references, sidecars, request evidence and
analysis scripts through the next runtime and compression decision. Its
`README.md` gives commands, input checks and detailed limitations. Recheck
with `micro_review.py`, `native_review.py`, `controlled_review.py`,
`quality_review.py` and the latter with `--extra`. Preserve the corresponding
bank, target and original local v14 build. Nothing retired.
