# Glimmer development

## Goal

Develop a smaller Muse-Glimmer-1.5-30B assistant matching or beating DFlash 2
throughput. Measure file bytes, incremental GPU memory and HTTP wall time.

## Authorized

2026-12-31. Philip selected Glimmer for development, paused Qwen4 and kept
Qwen3.5-4B as fallback. Overnight restoration, optimization and feature
preparation stopped at 06:03 Pacific. Philip subsequently directed integration
of the entire development stack into main. Reserve GCP for production.
Only development generation approved below. No production training, publication or cleanup.
2026-12-31. Philip chose the [pinned Unsloth NVFP4 GGUF](../docs/glimmer.md#target-and-training-status)
for both development and training supervision. Compare multiple drafters
on a couple of target variants at benchmark time. The second target is open.
IQ3 remains development only.
2026-12-31. Philip named the existing Glimmer DFlash 2 hybrid **BitDraft Dev**.
It uses W1A8 for 14 FFN matrices and Q4_K for the final down projection.
32K context is a fit constraint on 16 GB GPUs. Derive the workload mix from
the main training bank. A development subset of up to 10K prompts should
match its domains, input and output lengths, turn structure, thinking and
sampling mix, and effective training weights after masking and sampling.
2026-12-31. Philip authorized prompt bank repair, reconstruction and verification.
2026-12-31. Philip authorized a short local serving screen with an optional
Colab G4 comparison and a one-hour soft budget.
2026-12-31. Philip authorized enabling the Colab API in the bitdraft
project and one hosted MCP G4 allocation followed by release.
2026-12-31. Philip requested removal of the Colab CLI. Use Google's
hosted MCP endpoint at `https://colaboratory.googleapis.com/mcp` for
Colab. Keep the pinned historical CLI scripts for replay only.
2026-12-31. Philip authorized a temporary Colab concurrency check up to
four G4s and a GCP quota increase request from one to two RTX PRO 6000s.
This does not reserve Compute Engine capacity or start training.

## Done when

An approved Unsloth sample passes generation, feature capture, packed
training, resume, export and live verification. Architecture comparisons
use the same data and report complete-request throughput, file size and
incremental memory alongside the target-only and DFlash 2 controls.

## State

2026-12-31. Submitted two increases on project `bitdraft` at 16:19 Pacific
using its own quota project. Both showed one granted and two requested
on submission. Check current status with
`gcloud quotas preferences list --project=bitdraft --billing-project=bitdraft`.

| Quota | Request trace |
| --- | --- |
| Spot RTX PRO 6000, us-central1 | `2ef346a7-c025-4471-94be-909139a691b6` |
| GPUs, all regions | `1e5a2599-1d04-4eb9-9884-485f0ff242e2` |

Plan around one GPU until both quotas are granted. The earlier Colab
allocation below confirms single-GPU access. Two later MCP attempts
returned a precondition failure on the first G4 with zero active runtimes.
Eligibility alone does not establish simultaneous capacity.

2026-12-31. [Hosted Colab MCP](https://developers.google.com/colab/api/reference/mcp)
worked with Application Default Credentials and quota project `bitdraft`.
The Colab API remains enabled. The server listed G4 standard as eligible.
One create_runtime took 33.3 s. execute_code confirmed an RTX PRO 6000
Blackwell Server Edition, 97,887 MiB VRAM, SM 12.0, driver 580.82.07.
delete_runtime succeeded and list_runtimes returned zero. No model
uploaded or benchmarked. A successful allocation does not explain the
earlier CLI 503s. Removed the uv tool `google-colab-cli` and verified
G4 eligibility and zero runtimes again via hosted MCP in an isolated
Python environment with `google-auth[requests]`.

2026-12-31. Compared the pinned Unsloth NVFP4 GGUF (3fd47b68) with
Meta's official NVFP4 safetensors locally on CPU. All 416 transformer
projection matrices and the output head matched in packed FP4 codes,
block scales and tensor scales after repacking and undoing Q/K RoPE
permutation. All 156 MLP input scales matched. The official input table
is W4A16 NVFP4. Across all 202,048 rows, the Q8_0 table's relative L2
error after dequantization was 0.379% median, 0.555% p99, 0.933% max
and 0.338% for mask ID 201818. The Meta captures remain reference
diagnostics. Cross-target transfer needs paired acceptance and throughput
checks with each target's own generation settings.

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
The Q8-embedding GGUF is the selected teacher. Existing Meta captures
have a separate identity.

Recovery snapshots at `artifacts/recovery/snapshot-path` share the SSD.

2026-12-31. [Prompt checks](../results/local-qualification/glimmer-bank.md)
passed for 100K TRAIN, 64 fresh calibration rows and nested 1K, 3K and 10K
screens in `artifacts/glimmer/bank-v2/qualified/`. Use 3K by default. All
100,064 rows matched Unsloth GGUF tokenization and replayed against source
and token ledgers. Keep the 500K candidate pool, old calibration and earlier
draws out of fitting. All 12K agentic rows are synthetic terminal histories.
Historical isolation remains uncertified. Keep heldout24 and aliases,
GSM8K, MBPP, Dolly and existing excluded sources out.
Two official pilot captures are diagnostics only. No full training bank was
created. Before the MCP probe Colab showed 2,615.49 CU. GCP had one
unused Spot G4 quota slot. Credits and persistent training storage unverified.

## Next

### Overnight architecture screen

2026-12-31 20:10 Pacific. Philip approved local 5080 development, up to
300 CU on Colab, no GCP spend, preserving existing assets and integrating
verified work on main. Start with 1K TRAIN, extend toward 3K subject to
throughput. No production training or release. No architecture selected.

Preflight at e4690b02. Qualify native pinned Unsloth generation with
five taps, seeded temperature/top-p and greedy controls. Require matching
prompt hashes, valid token alignment, finite activations, per-tap INT8
relative error below 3% versus BF16, resume and live control parity before
ranking. Pilot greedy and sampled rows first. Expect about 50 decode
tokens/s (5080 bandwidth ceiling about 65 at 14.2 GiB read per token).
Profile below 22 decode tokens/s, stop on invalid provenance, tap errors,
<128 MiB GPU margin, <80 GiB free disk or a 10 minute stall. Expect
1K in roughly 3-6 hours depending on stopping and prefill. Re-evaluate
after pilot and first 100. Log sealed row and token counts.

For attention versus fixed history, use identical TRAIN family partitions,
same d3 anchors, matched capacity, at least two seeds. Look for >=0.05
additional correct prefix tokens per start on both seeds before expanding
a costly architecture run. Check disjointness, causal indexing and actual
history span. Proxies only prioritize screens. Decisions need complete HTTP
tokens/s, exact greedy parity, footprint and matched controls.

Pilot passed on three full answers at 47.21–49.91 output tokens/s
including prefill. Sampled row differed from greedy at 30/704 positions,
two greedy rows matched every step. Maximum INT8/BF16 tap error 0.685%,
909 MiB free after each request. Proceed to 128 and review. Hosted G4
returned a failed precondition, no session assigned.

Frozen-sign pilot resumed and reloaded exactly. CPU diagnostic on five
greedy TRAIN prompts found 184 correct prefix tokens over 120 starts with
normal visibility versus 107 at 16 and 173 at 512. Recheck on more rows.
Two-seed 32-row pilot has only 51% first-token shortlist coverage. Keep
architecture claims open. First 32 rows fit 0.545 ms/input and 20.60 ms
per generated token, plus 34.5 seconds packing. Overlap packing after 128.
