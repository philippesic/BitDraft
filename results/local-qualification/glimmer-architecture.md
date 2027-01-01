# Glimmer architecture and development controls

2027-01-01 Pacific, RTX 5080. **Carry forward BitDraft Dev with Q8_0
selector tables and Q4_0 convolution projections as a compact control.**
It saved 244 MiB on disk and 152 MiB of GPU weights with essentially flat
throughput on the small local panel. Keep the original for paired checks.
The two-seed scratch screen gave no reason to scale any design yet.

## Supervision

Used the [qualified TRAIN draw](glimmer-bank.md) and [pinned Unsloth
NVFP4 stack](../../docs/glimmer.md#running-an-architecture-screen). Code
from 34264a5e through 589a5059, same locked environment. The first native
prefill split diverged from HTTP on all ten prompts. Matching server
checkpoint boundaries at 64 and four remaining tokens fixed all 1,280
greedy IDs. Regenerated from zero with `capture-v2` from d40f7658.
Local batch one, Q4_0 KV, 18,432 context, 64-token prefill, 2,250 greedy
and 750 seeded temperature 0.7, top-p 0.9 prompts. No IQ3 supervision.

- 3,000 prompts, 4,799,758 input and 1,780,934 generated tokens. First 1K
  took 3h33m and the next 2K took 7h13m. Captures use 209 GiB.
  The audit found no missing rows, invalid hashes or alignment failures.
  Maximum reported grouped INT8 tap relative error was 0.71%. BF16
  controls exist for the first eight prompts. Only five retained greedy
  controls yielded a prefix comparison, too few to conclude equivalence.
- Excluded 318 rows. Overlapping reasons include 231 missing finals, 36
  invalid JSON, 28 unknown tools and four protected text matches. Of the
  2,682 remaining, 854 hit the cap. The audit checks structure and provenance.
  Semantic quality and historical isolation remain uncertified.
- 2,014 greedy and 668 sampled rows give 1,374,560 overlapping depth-three
  starts, of which 1,297,116 match greedy IDs across all three labels.
  Thinking dropped from 45.3% of windows before quarantine to 35.1% after
  it (45.5% of planned token caps). Code is 20.8% vs 24.2% planned,
  synthetic agentic 10.3% vs 13.6%, documents 12.2% vs 7.4%.
  All four structured/greedy/thinking rows were excluded. Replace missing
  coverage from disjoint TRAIN families before setting actual loss weights.
  Leave all quarantine, calibration and historical holds out of training.
- The `fit2` CPU pilot updated 646,921 parameters on six labels of row 1.
  Fourteen frozen sign matrices and the last Q4_K down projection stayed
  fixed. Exact optimizer resume, GGUF reload and both selector walks passed.
  The export matched all ten live target responses. This tests the training
  path on a single capture. No production corpus or full QAT run was made.

## Compact exports on the 5080

`tools.glimmer_aux` changed only two lookup tables and optionally ten
dynamic convolution projections. Verified the stored GGUFs and reloaded
them. B1, depth three, 8K Q4_0 GPU KV. Ten greedy TRAIN prompts, 14,988
input and 1,280 output tokens. Complete HTTP wall time, no warmup or
startup, cache RAM off, consistent decode 32. Target IDs, text and stops
matched in every draft case. The log and memory maps confirm actual model
placement. CPU input embeddings, all 53 target layers on GPU. Matched Q4_K
runs four draft blocks on CPU. Dev moves fusion, first three attention
blocks, selector tables and last down matrix to CPU. These speeds depend
on placement and do not rank all-GPU serving.

| Assistant | File MiB | CUDA weights MiB | Min free MiB | HTTP tok/s | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Target only | — | — | 965 | 38.83 | — |
| Matched DFlash 2 Q4_K | 1,797 | 415 | 439 | 42.44 | 826 / 1,309 |
| BitDraft Dev | 1,023 | 513 | 271 | 48.82 | 734 / 1,578 |
| Q8 selector only | 930 | 513 | 271 | 48.03 | 735 / 1,575 |
| Q8 selector and Q8 conv | 831 | 414 | 371 | 49.15 | 738 / 1,567 |
| Q8 selector and Q4 conv | 778 | 361 | 423 | 49.07 | 733 / 1,582 |

Controls from `aux4`. The other exports had their own controls in `auxsel`
and `aux8`, with Dev at 48.73 and 48.84. All cleared the 2% regression
guard. Treat sub-percent differences as noise. At 8K the compact Q4
variant used 542 MiB incremental peak VRAM, including overhead, and
404.63 MiB of mapped draft weights on CPU. Matched used 526 MiB incremental.
The mixed total hides different workloads. For compact versus matched,
HTTP tok/s for one prompt each were 70.18 vs 56.75 on direct code,
107.28 vs 71.57 on thinking, 50.40 vs 42.48 on documents, and
19.58 vs 20.38 on the 7,785-token synthetic agentic input.

Offline, 32 evenly spaced starts each on 679 retained greedy prompts
in the first 1K. Count correct prefix tokens from zero to three, excluding
the bonus. PyTorch with expanded BF16 output differs from native execution.
Mean Dev prefix 1.5720. Real Q8 selector alone 1.5700, plus Q8 conv 1.5683,
plus Q4 conv 1.5688. Q4 conv minus Dev was −0.0032 with 95% paired prompt
bootstrap [−0.0078, +0.0017], 2,000 resamples, seed 72. Simulated symmetric
four-bit selector tables fell to 1.407. Keep the selector at eight bits.

[Placement follow-up](glimmer-placement.md) moves the same 778 MiB export
back onto the GPU in stages and gives the matched control more GPU layers.
For speed, start with GPU fusion. Offload the last FFN down projection and selector
tables first at 32K. Leave more room when other applications share the GPU.

## Which layers need history?

Restoring the normal 2,048-position sliding window in just one late layer
helped considerably more than restoring it in an early layer. On the same
21,728 starts with frozen Dev, preserving it in the **last two** layers
and limiting the rest to 128 scored 1.477 vs 1.304 with the **first two**
preserved. Here layers are numbered from zero. Only target history is
masked. Slot interactions, positions and weights stay fixed. The all-native
mask reproduced every original prefix.

| Layer selected | Only this layer capped at 16 | Only this layer native, others 16 |
| --- | ---: | ---: |
| 0 | 1.546 | 0.917 |
| 1 | 1.504 | 0.933 |
| 2 | 1.460 | 0.931 |
| 3 | 1.224 | 1.049 |
| 4 | 1.206 | 1.106 |

Uniform history limits of 1, 16, 128, 512, 1,024 and native yielded 0.487,
0.904, 1.279, 1.480, 1.541 and 1.572 respectively. At 5,413 starts with
at least 2,048 prior tokens the last three scored 1.413, 1.512 and 1.586.
Keeping four initial states with the last 16 reached only 0.950 overall.
Zeroing the first two taps with native history dropped to 1.439.
Test cheap early layers with later retrieval, keeping all five raw taps.
The masks did not skip physical projection work or measure speed.

## Scratch models

`wide3000` at 8fb2c12c used greedy TRAIN families split by hash, 1,598
for fitting and 379 for diagnostics. Up to 64 contiguous starts per prompt,
104,345 fit and 24,343 diagnostic windows. Only 84,433 of the combined
128,688 had 512 prior states. All models saw the known token plus states
strictly before it, at most five taps projected to 256 channels each.
Width 512, up to 4,096 FFN units, about 9.06M trainable parameters each,
full frozen 202,048-row head, projected frozen embeddings. Batch 128,
AdamW at 0.001, initial head gain 0.25, four epochs. Each conditioned
model used true predecessors for training and its own predictions in
evaluation. The sign model binarized the FFN weights only.

| Variant | Seed 13 | Seed 37 | Mean | 95% paired difference vs conditioned |
| --- | ---: | ---: | ---: | ---: |
| Independent slots, latest state | 0.3795 | 0.3802 | 0.3798 | −0.0097 to +0.0013 |
| Conditioned, latest state | 0.3876 | 0.3805 | 0.3840 | reference |
| Conditioned, sign FFN | 0.3829 | 0.3785 | 0.3807 | −0.0074 to +0.0006 |
| Learned lag weights, 16 | 0.3863 | 0.3827 | 0.3845 | −0.0045 to +0.0053 |
| Learned lag weights, 512 | 0.3722 | 0.3814 | 0.3768 | −0.0117 to −0.0027 |
| Attention read, 16 | 0.3744 | 0.3681 | 0.3713 | −0.0179 to −0.0075 |
| Attention read, 512 | 0.3813 | 0.3654 | 0.3733 | −0.0155 to −0.0066 |

Intervals resample families 1,000 times after averaging seeds. No variant
improved the prefix by 0.05 on both seeds. Latest conditioned vs mix16 vs
read512 scored 0.427/0.419/0.402 for code, 0.168/0.175/0.166 for documents
and 1.058/1.065/1.045 for synthetic agentic prompts. An earlier 21-arm
1K shortlist test gave recurrence 0.385 vs 0.384 conditioned, with only
74.75% first-label coverage. None of this establishes the ceiling of a
trained large FFN, attention or latent recurrence.

Frozen replay independently matched every prompt pin and start on this
diagnostic fold. Dev scored 1.5655, compact 1.5625, Dev without selector
1.3868 and Dev with just one state 0.4841. Truncating Dev to 512 states
cost only 0.022 on code, but 0.187 on documents and 0.213 on synthetic
agentic. Keep these scenarios separate when simplifying context.

## Selector

On the compact Q4 export, `--selector-sweep --windows 32` on 3K gave
64,445 starts across 2,014 retained greedy prompts. Greedy prefix for
1/2/4/8/16 candidates was 1.376/1.479/1.529/1.558/1.573. The 16-way implementation matched
the reference walk exactly. First through third prefix survival was
70.8%, 50.5% and 36.1%. A label-informed top-16 oracle reached 2.348.
Scaling the correction by 0.5, 0.75, 1.25 or 1.5 hurt. Backward dynamic
programming maximizing expected prefix under row softmax at temperatures
0.5, 1 and 2 scored 1.574/1.578/1.582. Keep the learned 16-way greedy walk.
The small exploratory gains have no native timing or independent validation.

## Reproduction

Use the [screen commands](../../docs/glimmer.md#running-an-architecture-screen)
with new output paths, pinned local inputs, the locked environment and
watched GPU jobs. Use 1,000 rows and 32 windows for both `history1k`
and the layer sweep. To replay the main scratch screen use the 3K audit
and these options with `tools.glimmer_probe`.

```sh
--rows 3000 --seeds 13 37 --windows 64 --epochs 4 --batch 128 --width 512 \
  --channels 256 --expansion 8 --lr 0.001 --head-gain 0.25 --full-head \
  --arms latest conditioned mix16 read16 mix512 read512 sign_latest
```

For frozen matched starts pass `--windows 64 --probe-fold` to
`tools.glimmer_history` on the same 3K. See also the [prior work](glimmer-architectures.md)
and [width timings](glimmer-width.md). Synthetic two-FFN training at 16,384
intermediate width with 1,024 columns used 10.07 GiB peak. Binary STE
achieved 9,747 columns/s vs dense 15,814, excluding head and data.

## Artifact disposition

BitDraft maintainer retains `artifacts/glimmer/night/` (223 GiB) with
`dev`, audits, `capture-v2`, `fit2`, `aux1`, logs and all diagnostic reports
until a replacement corpus, export and paired baseline pass replay. Keep
`rows` and `fit1` solely for prefill failure reproduction pending authorized
retirement. Use `audit-3000.json` SHA-256
`cfe6d2f3469931308443c6cb7b947e17aa44df551d3db59946829252aad00819`.
Retain `artifacts/glimmer/serving/{real0*,aux*,place32,mixplace,mixback,longrepeat,fair8,fairrev,bodylong,q8long}`
and their runtime, qualified bank and recovery dependencies for parity
and placement replay until superseded and reviewed. No assets retired.
