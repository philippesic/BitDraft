# Glimmer development

## Goal

Develop a smaller Muse-Glimmer-1.5-30B assistant matching or beating DFlash 2
throughput. Measure file bytes, incremental GPU memory and HTTP wall time.

## Authorized

2026-12-31. Philip selected Glimmer for development, paused Qwen4 and kept
Qwen3.5-4B as fallback. Overnight restoration, optimization and feature
preparation stopped at 06:03 Pacific. Philip subsequently directed integration
of the entire development stack into main. Reserve GCP for production.
No bulk generation, production training, publication or cleanup authorized.
Use NVFP4 for supervision. IQ3 is development only.
2026-12-31. Philip authorized a short local serving screen with an optional
Colab G4 comparison and a one-hour soft budget.

## Done when

Source, native patches, tests and reproducible development commands live in
Git. A fresh checkout runs CPU data and QAT smoke tests. Separately, a full
screen needs approved data, model equivalence and matched live benchmarks.

## State

2026-12-31. [Filled-context screen](../results/local-qualification/glimmer-1231.md#filled-contexts-on-the-rtx-5080)
finished locally. Start B1 at depth three with Q4_0 KV on GPU. Target
roughly 400 MiB of GPU assistant weights and prioritize lower prefill
cost. Use the nvfp4-kv profile for speculative tests with quantized KV.
The existing hybrid fit 32K with 185 MiB spare and tied target-only on
one uncached 512-token reply. Both standard G4 requests returned 503.
The high-RAM variant was rejected. No active sessions or CU spent.

2026-12-31. Philip requested a local NVFP4 feasibility check. The 5080
ran both drafters with the same GPU target at B1, 2,048 context and depth 3.
Use the [placement settings](../native/glimmer/README.md#rtx-5080-at-2048-context)
for local development. Different amounts of CPU work affect the ranking.
The Q8-embedding GGUF is separate from the official NVFP4 supervision path.

2026-12-31. [Development guide](../docs/glimmer.md) and [workflow catalog](../glimmer/README.md)
cover the maintained package, pinned historical scripts and native profiles.
[Overnight evidence](../results/local-qualification/glimmer-1231.md) summarizes
the tested controls. Local recovery snapshots and all artifacts remain in
place. The snapshots share the SSD. The previous detailed record is preserved
in the recovery directory in `artifacts/recovery/snapshot-path`.

The 500K candidate pool was rebuilt from 118 files. Historical isolation is
uncertified. Keep 64 calibration rows reserved, 60K agentic rows quarantined,
the 1,200 replacements provisional and heldout24 and aliases protected.
Two official pilot captures are diagnostics only. No full training bank was
created. Colab G4 returned 503 with 2,615.49 CU last observed. GCP had one
unused Spot G4 quota slot. Credits and persistent training storage unverified.

## Next

Resolve exclusions and agentic coverage before bulk generation. Compare the
five-input and 26/38/50 three-input designs after retraining, controlling final
FFN precision. Keep raw grouped INT8 captures with BF16 controls. Confirm
greedy target equivalence on the intended runtime. Test batch 1 first, then
batch 2 by workload, using the same prefill and actual execution widths.
