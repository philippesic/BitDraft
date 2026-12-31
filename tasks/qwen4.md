# Qwen4-35B-A3B development

## Goal

Preserve the paused Qwen4-35B-A3B feasibility study. Glimmer is active. Establish a reproducible local
control, then decide which drafter designs deserve training from measured
verification cost, acceptance and end-to-end throughput.

## Authorized

2026-12-30. Philip authorized the Qwen4 infrastructure and screens, with
Qwen3.5-4B retained on a fallback branch. Use the RTX 5080 and available
Colab capacity for development. Reserve GCP for production training.
No production fit, publication or model switch for existing users yet.

## Done when

Local weights, placement and runtime are verified on audited Qwen4 DEV
inputs. Target-only, native MTP and compatible external drafters have
execution witnesses and greedy comparisons. Identify the limits of the
hybrid deployment separately from GPU-resident results. Qualify replay and
an independent training pilot before selecting a production design.

## State

2026-12-30. Cleanup supersedes the earlier local retention plan. Qwen4
weights, builds and runtime archive were removed. The fallback branch remains.
The local paths and results below are historical.

2026-12-30. Paused by Philip. Glimmer feasibility screens take priority.
No full migration approved. See the release board for development constraints.

2026-12-30. Local assets live under `artifacts/qwen4/`. The 4B fallback
branch is `fallback/qwen3.5-4b`. Its local runtime archive and weight
checksums are in `fallback/`. Keep the source runtimes and weights in place.

- Local control uses Unsloth UD-IQ3_S at
  `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` and llama.cpp
  `43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100`. Start with CPU PLE and
  15 routed expert layers on CPU. Check the actual GPU and host allocations.
- The 184-task DEV bank and 12-task subset use official tokenizer-compat
  `c93e56b88723044caa5fb44d752795e41f7a0cc8`. Rebuild with
  `.venv/bin/python artifacts/qwen4/eval/build.py --verify`. Keep all
  screening inputs and outputs separate from training and release gates.
- Colab G4 returned HTTP 503. No assignment or charge. The cloud bootstrap
  has separate IQ3_S and beanscrack NVFP4 manifests. No cloud timings yet.
- Upstream lacks the fork's CUDA consistency switch. Smoke checks alone
  cannot qualify a release. Preserve old 4B settings in the fallback.

## Next

Keep Qwen4 work paused until Philip reopens it.
