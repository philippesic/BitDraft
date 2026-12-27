# Native runtime and evaluation

## Runtime and helpers

Build the BitDraft `llama.cpp` fork (currently `bitdraft-runtime-v13` / local `v14`) with CUDA enabled, then register the build and compile the four C++ helpers in `native/`:

```sh
python -m bitdraft local-runtime CHECKOUT BUILD_DIR OUT
python -m bitdraft build-helpers RUNTIME_DIR OUT
```

[server.py](../bitdraft/runtime/server.py) launches `llama-server` via [child.py](../bitdraft/runtime/child.py) (`PR_SET_PDEATHSIG` death pact) with `GGML_CUDA_DECODE_CONSISTENT=32` and `--cache-ram 0` by default.

Use a single serving slot and normal context checkpoints for local v14
comparisons. The row cache and unpack corrections live in a separate
local build. Multiple slots can still change greedy outputs. Preserve
the exact runtime inventory alongside each result. See the
[runtime screen](../results/runtime-screen/result.md).

## Comparisons

Run paired multi-arm evaluations with:

```sh
python -m bitdraft compare SPEC OUT
python -m bitdraft live SPEC OUT
python -m bitdraft calibrate-depth SPEC OUT
```

Match target precision, tokenizer/template, exact prompts and output caps, generation policy, runtime, draft depth, KV type, and data role across arms. Complete-request throughput is always total emitted tokens divided by total HTTP request wall seconds; acceptance is total accepted drafts divided by total proposed drafts (excluding target correction/bonus tokens).

Greedy speculative arms must match target-only token IDs, text, and stop reasons on every request (standalone check: `python -m bitdraft verify-greedy SPEC OUT`). Sampled runs (temperature 0.7, top-p 0.9, 3 seeds) are qualified with `python -m bitdraft verify-sampler SPEC OUT` and paired by `(request, seed)`.

Use the CUDA verifier's full `result.json` as the sampling qualification
for a CUDA comparison. The runner checks the target and runtime hashes,
process exit, EOS tokens and all four native distribution cases for each
of sample-and-match and rejection. Qualified results record the receipt's
SHA-256. DEV pilots can omit qualification by setting it to `null`. Their
timings do not qualify a throughput claim.

The comparison runner verifies pinned inputs before execution and again
before accepting a result. Retain original fit or release digests when
building a new specification. A freshly computed hash alone can record
a bad cached copy as a new reference. See [F057](../results/binary-rehearsal/result.md#input-integrity).

## Selection

[stats.py](../bitdraft/eval/stats.py) computes stratified paired source-group bootstrap 95% intervals (keeping repeats and seeds within each source group together). A development candidate improves on a control only when the paired lower bound clears parity without regressing specialist or agentic completion strata. Keep general, thinking, sampled, long-context, tool-call, and agentic-coding results separate rather than pooling them.

## Public release gate

The frozen release gate definition lives at [release-gate-v1.json](../bitdraft/eval/release-gate-v1.json) with its pinned SHA-256 roster in [gate.py](../bitdraft/eval/gate.py):

```sh
python -m bitdraft prepare-gate SPEC OUT
python -m bitdraft gate-verdict SPEC OUT
```

`prepare-gate` produces category-balanced v2 general splits (880 prompts across two reversed-order halves) plus thinking (320), sampled (242 × 3), long input (180), agentic replay (60), tool calls (120), and unseen ReAct tool format (120). `gate-verdict` checks full roster coverage, exact row/response receipts, stock & 4-bit control bounds, and opposite-order session drift.

The target, candidate, stock and trained control must have distinct file
hashes. Both drift arms repeat the stock model and serving policy. Their
tokenized prompts and greedy outputs must match the corresponding general
split, including the target's stop reason.
