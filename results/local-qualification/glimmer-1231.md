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

## Artifact disposition

Preserve the local runtime controls, source assets, labels, captures, restart
states, model exports and job receipts under `artifacts/`. The [guide](../../docs/glimmer.md)
describes offline checks and the [native runtime](../../native/glimmer/README.md).
Open the [batch](../../glimmer/workflows/whiteboard/glimmer-research/batch-crossover.html),
[feature](../../glimmer/workflows/whiteboard/glimmer-research/taps.html)
and [selector](../../glimmer/workflows/whiteboard/glimmer-research/selector.html)
charts directly from Git. The recovered data is provisional.
