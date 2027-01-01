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

### Overnight screen

2026-12-31 20:10 Pacific. Philip approved local 5080 development, up to
300 CU on Colab, no GCP spend, preserving existing assets and integrating
verified work on main. No production training or release. No architecture
selected. 2027-01-01 03:28. Philip approved extra architecture screens
until 11 AM Pacific.

2027-01-01. [Architecture results](../results/local-qualification/glimmer-architecture.md)
and [placement](../results/local-qualification/glimmer-placement.md).
Local Unsloth capture, resume, export and greedy controls ran. All 3K
rows in `artifacts/glimmer/night/dev` passed integrity checks. The first
audit quarantined 318 rows for answer quality. The original flat
prefill `night/rows` failed and remains diagnostic only. Five overnight
Colab G4 requests failed precondition. No cloud training or GCP spend.

2027-01-01. Philip approved using clean reasoning stopped at the cap
for draft supervision only, regenerating development gaps and applying
the rule across the 500K pool. [Supervision v2](../results/local-qualification/glimmer-supervision.md)
recovered 229 traces and filled all 89 slots from 165 new TRAIN captures.
Use `night/supervision-v2/audit-3000.json` with the ordered selection.

Keep original Dev as a control. Also use `night/aux1/Q4_0/dev.gguf`
with Q8_0 selector tables and Q4_0 convolution projections. Keep Q4_0
GPU KV. The 32K Q8_0 512-token replay diverged from its target even
at one KV split. Never credit throughput on mismatched outputs.
At 8K use `gpu_body` on an idle 5080. At 32K use `gpu_fc_attn` with
the final down projection and selector tables on CPU, or `gpu_fc`
for additional headroom. Keep the 128 MiB minimum free VRAM guard.

## Next

- Compare pretrained Dev with cheaper early layers and longer history
  in the last two. Keep the 16-way selector. No scratch architecture
  reached the +0.05 prefix threshold on both seeds. Measure live
  throughput, memory and parity before choosing a design.
- Resolve the Q8_0 long request divergence before any Q8 serving claims.
  Start with the first 158 matching IDs in `serving/q8long` and isolate
  serial vs multi-token verification at that boundary.
- Before production, check answer quality, review structured and tool
  format coverage and choose weights from realized training windows.
  Preserve protected splits and assets. Independent evaluation remains necessary.
