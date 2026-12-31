# Glimmer 1.5 overnight development screens

2026-12-31 Pacific. RTX 5080. Frozen development results on synthetic prompts.
All rates are total output tokens over complete HTTP seconds including prefill.
Use within-panel comparisons only. No production training or release selection.

| Target and workload | Target | W1A8 | Final down Q4_K | Matched Q4_K |
| --- | ---: | ---: | ---: | ---: |
| IQ3, B1 d3, 5 prompts in both orders | 63.72 | 83.52 | 92.34 | 101.89 |
| Local Q8-embedding NVFP4 GGUF, B1 d3, 4 prompts in both orders | 50.05 | 83.68 | 87.97 | Unmeasured |

The down-only hybrid weighed 1,022.53 MiB vs 967.20 for W1A8 and 1,796.71
for matched. It used an extra 1,268 MiB over IQ3 target alone vs 1,212
and 2,042 respectively. The down-only result gained 10.56% over corrected
W1A8 and trailed matched by 9.37%. Up plus down gained nothing further.
On the local NVFP4 GGUF, minimum sampled free memory was just 156.75 MiB.
One code prompt supplied nine of eleven extra acceptances. The local target
uses different embeddings than official NVFP4. Prefill schedule changes
can change target IDs. Keep prefill fixed and validate every reply.

Four-column tiling in the integrated exact IQ3 control took matched d3 from
51.136 to 103.395 tok/s. W1Ax fusion changed throughput by 0.036%.
The original W1 export accidentally used target score scaling. Raw draft
scores raised 74.83 to 85.62 tok/s in a separate comparison. Q6_K added
138 MiB without a throughput win. Keep FA on, DC32, split KV 8 and tile 4.
For short fixed-length replies B1/2/4/8 changed +55.5/−3.4/−33.0/−37.5%.
B2 gained 1.7% with 1,536-token inputs and 11.6% under natural stopping in
a refilled queue. Compare with target-only separately for each workload.

## Feature and training controls

On 59 overlapping starts from three synthetic official NVFP4 streams, raw
W1A8 achieved 110/152 correct prefix tokens at d3/d5. Retaining only 38 and
50 yielded 94/117. Adding 26 gave 108/140. Earlier inputs partially offset
one another. These were zero masks. Changing the FC physically would save
47.53 MiB for two omitted taps. Combined with the down-only change this
would project to about 975 MiB. No narrower model was trained or timed.

Independent logit maxima, learned selection and the label-informed top-16
ceiling reached 128, 152 and 209 at d5. The one-update export scored 108/156,
the two-update export 110/153. Keep raw. Gains were concentrated on one
stream. CPU rankings and truncating wider blocks could reverse conclusions.
The paired CUDA check took 16.58–16.89 s including setup. Incremental KV
reuse changed four walks in the diagnostic probe and was rejected.

Official capture reproduced 2,637 synthetic decisions through 4,096 positions.
Two real diagnostic rows reproduced all 874 decisions. Grouped INT8 used
359.64 MB on the synthetic sample, 49.1% less than BF16.
Reduced 2,560-wide FFNs with 48 windows reached 747/1,121 overlapping
labels/s at d3/d5 and resumed exactly. Full-width frozen signs fit locally.
Unrestricted full QAT is projected at 37.63 GiB before workspaces.

## Follow-up on local NVFP4 placement

2026-12-31 Pacific. [RTX 5080 settings](../../native/glimmer/README.md#rtx-5080-at-2048-context)
for B1 d3 with 2,048 context. The target has Q8_0 CPU input embeddings
and 14,225.73 MiB of GPU weights. The four short synthetic inputs total
709 tokens. The separate long input has 1,863. Each request produced 160
tokens. Pooled HTTP tok/s include prefill and exclude startup and a
32-token warmup. Ran target, hybrid, matched and then reversed the order.

| Placement | Short | Long | Short accepted / proposed per pass | Min free MiB |
| --- | ---: | ---: | ---: | ---: |
| Target only | 51.29 | 40.07 | — | 924.75 |
| W1A8 final down Q4_K, selected projections on CPU | 70.40 | 47.16 | 352 / 848 | 230.75 |
| Matched Q4_K, four draft blocks on CPU | 56.92 | 42.45 | 410 / 674 | 394.75 |

Both drafters matched target-only IDs, text and stops for every request
in both orders. Acceptance counts repeated and matched server counters.
These are local placement results. Matched Q4_K accepted more tokens and
paid for much more CPU work. A less aggressive hybrid placement reached
122.75 MiB free during long prefill and tripped the 128 MiB stop guard.

At 1,024 context, moving target blocks 0–3 to CPU with
`-ot '^blk\.[0-3]\.=CPU'` kept both draft bodies on GPU. One short pass
reached 26.70 target, 36.55 hybrid and 44.58 matched tok/s. Both matched
that target, which differed from the GPU target on one of four responses
at output index 82. Keep placement fixed during comparisons.

## Filled contexts on the RTX 5080

2026-12-31 B1 sanity screen, local Q8-embedding NVFP4 GGUF, 53/53
target layers offloaded, 14,225.73 MiB CUDA model buffer and 1,362.69 MiB
mapped on host. Same draft placements as at 2K. Each cell has one
synthetic retrieval and code request after warmup and a short code prompt.
No prompt cache hits or truncation. All three receipts were returned in
order. This checks gross failures only. Outputs may differ across KV types.

The original NVFP4 runtime missed the Q4 speculative control at generated
indices 29 (code) and 17 (retrieval) at 8K. Its target-only vector
consistency counter was zero. Exclude those speculative timings. The
[optional profile](../../native/glimmer/README.md#filled-contexts-on-the-rtx-5080)
extends the vector and split rules to equal Q4_0 or Q8_0 K and V for
128-wide heads. Both counters fired. All 27 corrected speculative responses
across nine placements matched their own target IDs, text and stops.
Server draft and acceptance counters agreed with per-request counts.

### Complete requests

Each entry is output tok/s over HTTP wall time including prompt processing,
followed by decode tok/s in parentheses. The 128-token cases filled all
but 256 input slots. The 512-token variant used 32,128 input tokens and
asked for a CLI and more tests. Compare within a row.

| Context, KV, output | Target | W1A8 hybrid | Matched Q4_K DFlash 2 |
| --- | ---: | ---: | ---: |
| 8K Q4, 128 | 19.38 (48.35) | 18.92 (65.62) | 19.78 (56.60) |
| 16K Q4, 128 | 11.73 (47.02) | 11.16 (82.35) | – |
| 16K Q8, 128 | 11.64 (47.02) | 11.02 (79.04) | – |
| 32K Q4, 128 | 6.41 (44.55) | 5.64 (61.06) | 6.19 (49.52) |
| 32K Q8, 128 | 6.39 (44.70) | – | 6.15 (50.30) |
| 32K Q4, 512 | 18.04 (44.55) | 18.04 (63.97) | 18.73 (54.23) |

With the same 32K Q4 window but only 178 input tokens, the 128-token
code request took 2.606, 1.809 and 2.153 s respectively in serve04.
That is 49.1, 70.8 and 59.5 output tok/s including prompt processing.

At 32K Q4 the 128-token requests took 19.95, 22.69 and 20.69 s.
For 512 tokens, prompt processing took 16.90, 20.39 and 17.90 s and
total time was 28.38, 28.38 and 27.33 s. The hybrid spent its decode
savings on prefill. Prioritize low prompt processing cost and measure
prefix reuse separately. These single requests do not establish a
general crossover or rank fully GPU-resident assistants.

### Memory and placement

At 32K, target Q4 KV used 117.01 MiB global plus 24.70 MiB sliding
window. Q8 used 221.01 plus 46.65 MiB. Q4 left 849 MiB free target-only,
185 MiB with the hybrid (512.92 MiB CUDA weights and 45 MiB draft KV)
and 353 MiB with matched (415.09 MiB CUDA weights, four blocks in RAM).
At 16K the hybrid left 243 MiB with Q4 and 169 MiB with Q8. At 32K
Q8 matched left 227 MiB. The hybrid Q8 estimate fell below the 128 MiB
stop guard at 32K so it was omitted. Holding hybrid overhead fixed,
400 MiB of GPU weights projects to 298 MiB free with Q4 and 172 MiB
with Q8. A different assistant needs fresh allocation measurements.

Original target-only controls with Q4 and 128 output tokens, using
`--no-kv-offload` for CPU attention, compared on the same build.

| Input | GPU wall / decode tok/s | CPU wall / decode tok/s | VRAM saved |
| ---: | ---: | ---: | ---: |
| 16,128 | 10.85 s / 47.61 | 13.36 s / 36.67 | 44 MiB |
| 32,512 | 19.90 s / 45.45 | 25.23 s / 32.05 | 96 MiB |

Keep active KV on GPU. CPU attention raised wall time by 23% and 27%.
No custom tiered cache was tested. At 32K target-only FP16 took 18.70 s
and left 521 MiB free, too tight for the existing hybrid.

### Verification budget

Median synchronized milliseconds, eight repetitions per cell, all rows
checked byte-for-byte against serial logits. Guarded exact NVFP4 dispatch
was observed at widths six and eight. The HTTP runs used depth three.

| Prefix and KV | 1 | 2 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 Q4 | 20.15 | 21.36 | 22.19 | 24.42 | 30.33 |
| 7,936 Q4 | 21.30 | 23.13 | 25.23 | 28.54 | 35.89 |
| 32,512 Q4 | 22.92 | 26.00 | 30.45 | 36.19 | 45.82 |
| 512 Q8 | 20.13 | 21.37 | 22.15 | 24.42 | 30.34 |
| 7,936 Q8 | 21.25 | 23.08 | 25.11 | 28.46 | 35.78 |
| 32,512 Q8 | 22.75 | 25.88 | 30.24 | 36.00 | 45.48 |

At two committed tokens per round including the bonus, a width-four
verifier leaves 2 × 22.923 / 1.25 − 30.453 = 6.22 ms for all remaining
work to reach 1.25× decode at 32K Q4. That is a design budget conditional
on acceptance. Prefill is extra. Begin with depth three.

## Artifact disposition

Retain local evidence under `artifacts/glimmer/serving`. Use serve01,
serve02 and servecpu for original target controls, serve04–06 for the
corrected comparisons and widths02–03 for the verifier. Exclude the
partial relink in serve03 and widths01. G4 allocation failed, so there
is no cloud comparison.

Keep local command lines, logs, metrics, memory samples and replies in
`artifacts/glimmer/nvfit01` through `nvfit04`. The 2,048-context comparison
uses the target in 02, drafters in 03 and all three in 04.
Preserve the local runtime controls, source assets, labels, captures, restart
states, model exports and job receipts under `artifacts/`. The [guide](../../docs/glimmer.md)
describes offline checks and the [native runtime](../../native/glimmer/README.md).
Open the [batch](../../glimmer/workflows/whiteboard/glimmer-research/batch-crossover.html),
[feature](../../glimmer/workflows/whiteboard/glimmer-research/taps.html)
and [selector](../../glimmer/workflows/whiteboard/glimmer-research/selector.html)
charts directly from Git. The recovered data is provisional.
