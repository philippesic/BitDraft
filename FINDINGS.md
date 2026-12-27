# Findings

Active and published research conclusions. Earlier November 2026 findings (`F001`–`F046`)
and their raw measurement records are archived verbatim in Git tag `archive/pre-cleanup`
and the local backup outside this repository.

## Training and evaluation audits

### F055: What does WSP shortlist size buy on fresh DEV?

Deriving rows at startup saved 35.39 MB with matching per-request counts.
Increasing to 65,536 rows added about one acceptance point on both panels,
with flat speed. Reranking 24,576 rows reversed direction between panels.
[Measurements and provenance limits](results/wsp-dev-shortlists/result.md).

### F054: Do three-label windows improve four-bit acceptance?

Across two shuffles and 60 matched families, the expanded pass gained
0.11 percentage points at cap 512, adjusted interval −0.21 to +0.41.
Update time increased 24%. Keep `full15` as the control.
[Exposure, restart and paired comparisons](results/four-slot-screen/result.md).

### F053: Can the writer reproduce its own training targets?

Eight-slot generation changed 19 of 25 greedy answers on repeat. With one
slot, context checkpoints disabled and 32-token replay, all 15,818 greedy
transitions matched on the pilot and all 279,284 on the larger slice.
Direct fusion preserved all 32 feature payloads in both timing orders.
The [2026-12-26 review](results/fresh-bank/result.md#follow-up-review-on-2026-12-26)
found one malformed TRAIN prompt and a contact pattern in one unscored
DEV trace. Rebuild before reuse. [Measurements and limits](results/fresh-bank/result.md).

### F052: What should change before another full QAT run?

Four-slot training could use 42.2% more windows on 987 audited TRAIN records.
With current grouping, one prompt would get 585 of 11,787 steps. A pooled DEV
gain also masked a 2.96-point general deficit. Separate eligibility, weighting
and serving quality. A guarded calculation matched the reference gradients on
17 synthetic RTX 5080 shapes, with about 1.1× projected update throughput.
[Audit, counterexamples and reproduction](results/qat-readiness/result.md).

## Released models

### F051: How much speed does the 166 MB WSP model retain?

The packed model cut W1_M file size 40.6% and kept 95.3% of its general throughput.
It passed the Q4_K_M release gate, running at 1.007× released DFlash on general prompts,
1.238× on tools and 0.986× on long inputs. Original W1_M remained faster on all seven.
[Result](results/wsp-release/result.md).

### F050: Can weight-space programming compress the non-FFN weights of W1_M without losing acceptance?

Protecting extreme attention activation-spike channels (`ch 0`, `ch 850`, `ch 177`) and
per-tap fusion spikes in FP16 with weighted-ALS full-Hessian GPTQ and sensitivity/tap-energy
bit allocation cut the drafter from `279.4 MB` to `166.0 MB` (−40.6% vs W1_M, −56.4% vs
DFlash Q4_K_M) with minimal offline acceptance loss after matched QAT polish.
[Result](results/weight-space-programming/result.md).

### F049: Can exact consistency-mode verification run faster, and do KV quantization or draft trees help?

Yes for exact consistency-mode verification; no for batch-1 KV quantization or wide draft trees.
`SAFE_FUSION`, `SPLIT_KV=8`, and `WIDE_MMVQ` in `bitdraft-runtime-v12` lifted exact W1_M greedy
decode (`GGML_CUDA_DECODE_CONSISTENT=32`) by +7.5% on mixed DEV and +22.2% on 4K–16K long prompts.
[Result](results/verification-and-trees/result.md).

### F048: How does BitDraft W1_M scale past batch one on the RTX 5080?

With `bitdraft-runtime-v11` (`multislot_dflash_v1` and 8-slot tiled `recovered_imma`), W1_M
passed 704/704 mixed-length stress runs, widens its lead over the 4-bit control at B=2 and B=4,
and beats target-only through B=6 on mixed 128-cap prompts and B=8 on decode-heavy 512-cap prompts.
[Result](results/multislot-scaling/result.md).

### F047: Does signed Hadamard improve drafting on the RTX 5080?

After 4,000 updates from BF16, rotated W1 accepted 46.1% versus ordinary W1 at 49.9% and
four-bit at 61.7%. Domain-specialized W1_M led its trained four-bit control by 9.1% on
64 llama.cpp code prompts. [Result](results/5080-research/result.md).

### F042: Does the retrained one-bit release beat Baseline on the frozen public gate?

Yes. After 825,000 updates on 100,000 licence-audited prompts, the 279 MB W1_M file
(65,536-row shortlist) ran 1.058× stock Baseline on the 880-prompt general scenario and
1.061× a same-data 4-bit control, with all five guardrails above 1.00.
[Result](results/release-retrain/result.md).

### F034: Does the leader's result come from one bit or from our training data?

Matched-data 4-bit controls accept more per round than one-bit, while one-bit stays ahead
or level in serving speed through cheaper feed-forward rounds and compact vocabulary scoring.
[Result](results/one-bit-attribution/result.md).
