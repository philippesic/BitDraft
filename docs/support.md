# Supported behavior and qualification limits

Public entries cover prompt admission, teacher capture, W1_M CPU/CUDA updates,
optimizer-preserving recovery, GGUF export, native requests, tool episodes and campaign
coordination. See [benchmarks](benchmarks.md), [execution](execution.md), [data](data.md)
and [model](model.md) for contracts; [FINDINGS](../FINDINGS.md) for measured conclusions.

## What current checks establish

The full local gate tests reduced CPU fixtures, required coverage and negative/control
rule specimens. Numerical dependencies install independently from the old checkout.
CPU passes do not certify hardware, native outputs, useful learning or performance.
[Checks](checks.md) names each lane; GPU evidence lives with its result and frozen source.

Separate RTX 5080 measurements establish original HE4broad next-update parity and scoped
[FP16 adoption](../results/fp16-storage-adoption/result.md). Native greedy outputs/stopping,
CPU sampler controls with neural GPU requests, CUDA kernel activation, tool trajectories,
train/eval recovery and retention have execution receipts. Read each cohort and condition;
one successful path does not qualify arbitrary inputs or configurations.

## Unsupported or unqualified paths

| Area | Boundary |
| --- | --- |
| Models | Current W1_M/DFlash/Qwen3.5-4B family. Q4KM and NVFP4 targets have separate identities. New families need graph, taps, vocabulary, checkpoint and native qualification; no model plug-in registry exists. |
| Storage | FP16 teacher features qualified for W1_M/Q4KM; training converts them to FP32 on the device. NVFP4 capture and bounded continuation used FP32; its FP16 storage needs separate evidence. |
| Hardware | GPU evidence is RTX 5080 with the pinned toolchain. Other hosts/devices are unqualified; the numerical wheel does not support the 2080 Ti's sm_75. Runtime v10 lacked an `sm_80+` dispatch guard; public `bitdraft-runtime-v11` guards `recovered_imma` with `ampere_mma_available` and falls back to DP4A below `sm_80`, though non-RTX-5080 GPUs remain unmeasured. |
| Context | Real 13,974/14,651-token inputs passed bounded CUDA updates; grouped updates were measured up to 13,470 tokens under the memory rule. Protocol limits are not proof of every length or workload. |
| Selection | Short DEV leader, full-request experimental incumbent and latest recovery are separate. Workflow/harness regressions cannot be hidden by a request score. No automatic deployment promotion. |
| Generalization | Public source exposure is unknown. Fixed DEV mixtures and one-project workflows do not prove real-traffic prevalence or unseen application transfer. Independent confirmation needs new curation and access receipts. |
| Per-slot rounding | Qualified on the RTX 5080 for W1_M/Q4KM on the 60-request screen: default parity exact, per-round cost 0.002–0.05 ms, no acceptance gain in a 35-minute calibrated run ([result](../results/release-candidate-screen/result.md)). Other cohorts and lengths are unmeasured. |
| Plain feed-forward control | Qualified on the RTX 5080 for fresh runs on fused TRAIN records with Q4KM target features: 2,000 and 21,000 updates, 12.0 GiB peak, exports served exactly on runtime-v8 for Q4KM and NVFP4 targets ([result](../results/one-bit-attribution/result.md)). No resume, continue or branch; campaign checks and round diagnostics are not wired for it. |
| Shortlist-only vocabulary table | Qualified on the RTX 5080 for the W1_M leader with the Q4KM target on runtime-v10: identical drafts to the full-table shortlist file on the 60-request screen and the 120-request panel, and exact outputs on the five release scenarios in one arm order ([result](../results/shortlist-only-table/result.md)). NVFP4, other shortlists and other drafters are unmeasured. |
| Release drafter (retrained, 65,536-row shortlist-only file) | Qualified on the RTX 5080 with the Q4KM target on runtime-v10 at depth 3, batch one: exact greedy outputs and qualified sampled outputs on all seven scenarios of the frozen public gate (1,922 prompts; sampled prompts at three seeds), in four rotated arms; NVFP4 on general only; a clean install from the published runtime source reproduced 120 tool-call outputs exactly ([result](../results/release-retrain/result.md)). Multi-slot concurrent serving (`B = 1..12`, Q4KM target, `-kvu`) is measured on `bitdraft-runtime-v11` on DEV cohorts ([result](../results/multislot-scaling/result.md)). Exact consistency-mode speedups (`decode_consistent_opt_v1`: `SAFE_FUSION + SPLIT_KV=8 + WIDE_MMVQ`, +7.5% DEV-36 mixed / +22.2% DEV-10 long 4K–16K, 46/46 exact vs own target) are published in `bitdraft-runtime-v12` ([result](../results/verification-and-trees/result.md)). Optional 32K/24K compact shortlist GGUFs are verified on DEV-18 (`18/18` exact) and not rerun on the 1,922-prompt release gate ([result](../results/weight-space-programming/result.md)). Other GPUs, multi-slot NVFP4 and non-`-kvu` multi-slot serving are unmeasured. |
| Shortlist-only file without vocabulary rows | Qualified on the RTX 5080 for the W1_M leader with the Q4KM target on the internal derived-rows prototype: rows built at start-up equal the shipped rows byte for byte, and drafts are identical to the shortlist-only file's on the 60-request screen and 8 pilot tasks, in one arm order ([result](../results/shortlist-derived-rows/result.md)). Not included in public `bitdraft-runtime-v11`; the panel, release scenarios, NVFP4, other shortlists and other drafters are unmeasured. |
| Built-in draft head arm (`"draft-mtp"`) | Measured on the RTX 5080 with the Q4KM target on runtime-v10, greedy screen and panel at depth 3: exact outputs on all 180 requests, served by naming the target file as the drafter ([result](../results/claim-comparators/result.md)). Thinking-on, sampled and agentic scenarios, the shortlist and NVFP4 are not measured |
| Exposure | Dataset-local counters and lineage survive; per-position lifetime history across changed recipes/corpora is incomplete. |
| Historical data | The eight-prompt discrepancy remains unresolved; see [deduplication](../results/null-topic-deduplication/result.md). |

These are capability boundaries, not new allocations. Active work belongs in `tasks/`;
old pending/active labels do not authorize work. Preserve healthy jobs and verify owners
before recovery. GPU workers refuse competing compute jobs and take a host lease.

[CPU](../benchmarks/cpu/README.md) and [Metal](../benchmarks/metal/README.md)
serving are experimental. With [selective verification](../benchmarks/verification/README.md)
both drafters matched the original target across a [36-prompt DEV screen](../results/serving-followup/result.md)
on Ryzen AVX2 and M3 Max Metal. The CPU configuration disables repacking.
[Default Metal verification](../results/metal-serving/result.md) can change greedy
tokens. No cross-platform release qualification follows from these checks.

## Reusing historical implementations

[Evidence access](evidence.md) identifies independent archives and remaining raw-input
limits. Verify required source, dependencies and operands before reuse. Recovering a
report is distinct from reproducing its experiment. Never silently reset Adam, RNG,
source initialization or exposure to make a historical import succeed.
