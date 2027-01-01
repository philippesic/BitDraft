# Smaller Glimmer drafters

2026-12-31 · Research proposal for Muse Glimmer 1.5 30B NVFP4, RTX 5080 16 GiB.
No published result located establishes parity on this setup.

**Test a narrow, parallel drafter with a learned filter over recent target
features. Give one small cross-attention layer the same inputs as a control.**
Keep the target head and DFlash 2 path selector initially. This isolates the
value of content-dependent history lookup while both designs can skip most
prompt processing.

## What must improve

In the [local batch-one screens](glimmer-1231.md),
the 1,022.53 MiB BitDraft Dev hybrid beat 1,796.71 MiB matched Q4_K DFlash 2 on short
requests at 2K (70.40 vs 56.92 HTTP tok/s). Matched ran four blocks on CPU.
At 32K Q4 KV with 512 output tokens, the hybrid decoded faster (63.97 vs
54.23 tok/s) but spent 2.49 s more on prefill and lost overall (18.04 vs
18.73 tok/s). At unchanged decode cost it needed to save **1.05 s** to tie
that single request. With 128 output tokens, target-only beat both.

Aim for roughly **400 MiB of GPU weights** with the target placement fixed.
The [local estimate](glimmer-1231.md#memory-and-placement)
leaves 172 MiB free at 32K Q8 assuming unchanged overhead. Measure peak
allocations against the 128 MiB guard. Count host weights, exported bytes,
incremental GPU memory and draft state separately.

## First comparison

1. **History.** At anchor `t`, expose its known token embedding and the five
   [target taps](../../docs/glimmer.md#maintained-entrypoints) through `t−1` only.
   Capture just the prompt tail, then project newly committed rows once into
   a ring. Mask missing history and discard rejected rows. Compare last row,
   uniform pooling and learned per-group lag weights over 16 and 64 rows.
   Keep a direct last-row path. Give each future slot a learned offset.
   Compare one small slot-to-ring attention read at the same width and window.
   A fixed filter can learn recency but cannot choose a different lag for
   each query. Profile capture and transfer to verify prefill work really fell.
2. **Slot interaction.** Compare independent slots, a two-tap causal
   convolution and a shared gated recurrence over the three draft latents.
   Reset at each anchor, batch all output projections once and keep the
   selector fixed. Latent recurrence adds serial work and cannot observe
   which predecessor token wins. Separately ablate the selector on identical
   logits. Only try a recurrent shortlist corrector if recall stays high
   while selection fails.
3. **Width.** Compare 2,048 and 3,328 residual channels with higher-precision
   input/output adapters back to the shared 6,656-wide interface. At fixed
   width compare Q4_K and W1A8 FFNs, then spend the saved bytes on wider
   binary FFNs with a Q4_K final down projection. Match total resident bytes
   and training exposure. Three binary matrices of dimensions `d × f` cost
   `3df/8` bytes for signs alone. Count scales, packing and activation traffic.
   A separate folded BF16 head at width 2,048 alone costs 789.25 MiB
   (202,048 rows). Time the shared head and top-16 gather separately.

Keep a full-width control. The [local two-layer probe](glimmer-width.md)
timed 6,656-channel W1A8 bodies at 0.336 and 0.486 ms for intermediate
widths 32,768 and 49,152 at four columns. Adding five-tap Q4_K fusion
(~119 MiB) and replacing the final binary down matrix with Q4_K (~91 or
136.5 MiB extra) projects to **367 or 491 MiB** before other weights. Start
with 32,768. The probe excludes those changes, training and acceptance.

## Evidence behind the choices

| Question | Closest evidence and limit |
| --- | --- |
| Can recent history be compressed away? | [LongSpark, Fig. 5 and Table 5](https://arxiv.org/pdf/2609.37029) uses a boundary state, global summary and 256 recent target KV entries. Removing recent KV cut Qwen3-8B mean accepted length from 4.69 to 3.71 and LongSpec 32K from 2.88 to 1.90. Its [implementation](https://github.com/Hao-Yuan-He/LongSpark) still uses attention. Short learned filters remain a hypothesis. |
| When to restore attention? | [H-Spec, Fig. 7](https://arxiv.org/pdf/2609.24197) pairs last-token-initialized Mamba with target KV attention. The hybrid beat Mamba alone by 28.9–45.1% in accepted length, with different context access. If distant copy or tool references fail, test [LEND’s borrowed target heads](https://github.com/TUDa-HWAI/LEND) or [sparse span retrieval](https://arxiv.org/abs/2612.45354). Charge for reading quantized target KV. Persistent [HyFlash](https://arxiv.org/pdf/2611.07263) memory also processes prompt history. |
| Can slots coordinate without self-attention? | [DNeo, Table 9](https://arxiv.org/pdf/2611.21925) kept prefix attention and convolutions on Qwen3-4B. Removing masked-slot self-attention gave 2.859 vs 2.855 accepted length. Conversely, disabling cross-slot attention at inference in [HyFlash, Table 3](https://arxiv.org/pdf/2611.07263) dropped late conditional accuracy from 0.77 to 0.71. Test the replacement after training. |
| Why retain token conditioning? | [Hydra](https://arxiv.org/abs/2402.05109) improved on independent Medusa heads. [Apple’s ReDrafter](https://github.com/apple/ml-recurrent-drafter/blob/main/recurrent_drafting/modeling_drafter.py) feeds predicted embeddings back and scores vocabulary each step. [DFlash 2](https://github.com/ggml-org/llama.cpp/blob/43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100/src/models/dflash2.cpp) scores adjacent candidate pairs in parallel. [DSpruce](https://arxiv.org/abs/2612.25909) confines recurrent corrections to a shortlist. Locally, independent, selected and oracle d5 prefixes totaled 128, 152 and 209 tokens on 59 overlapping starts from three older streams. |
| Will smaller mean faster? | [NarrowSpec, App. J](https://arxiv.org/pdf/2611.23835) found quarter-width DFlash on Qwen3-8B lost 3.4% acceptance length with additional W4A4 quantization and delivered 0.99× vs same-width BF16. [FLASHLight](https://arxiv.org/abs/2612.46042) found later slots especially sensitive. [BitMTP](https://arxiv.org/abs/2610.28500) trains a low-bit self-drafter. None establishes the W1A8 width tradeoff here. |

## Decision rule

Weight the comparison by the training bank’s workload mix on disjoint
prompt families. Use the [local target and serving controls](../../native/glimmer/README.md#filled-contexts-on-the-rtx-5080).
Report top-16 prefix ceiling, actual self-conditioned prefix survival by slot
and committed tokens per verifier call including the bonus. Keep true widths
4 and 6 separate. At 32K Q4, two committed tokens per width-four round leave
6.22 ms beyond verification for 1.25× decode. Remeasure at actual acceptance.

Require a smaller export and at least matched total output tokens per total
HTTP second including prefill. Repeat in reversed order against matched,
hybrid and target-only. Separate short, filled, reuse, agentic and sampled
workloads. Check greedy IDs, text, stops and dispatch counters against each
matching target-only run. Report prompt-level uncertainty and regressions.

Open llama.cpp PRs checked December 31 offer separate controls.
[#35503](https://github.com/ggml-org/llama.cpp/pull/35503) drafts a full block
then verifies a prefix, changing proposals. [#35918](https://github.com/ggml-org/llama.cpp/pull/35918)
keeps top-k on the head device in split setups.
[#36131](https://github.com/ggml-org/llama.cpp/pull/36131) branches the selector
lattice. Defer trees until verifier cost is measured. [PASTree](https://arxiv.org/abs/2612.38485)
used specialized kernels and a 48-node tree on Glimmer 30B/H100.

## Artifact disposition

Literature review only. No generated model artifacts.
