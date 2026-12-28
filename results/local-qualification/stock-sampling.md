# Stock DFlash sampler storage across slots

December 27, 2026, RTX 5080. The [local fix](../../native/stock-sampling.patch)
keeps backend sampling and batched verification enabled. Apply it on top of
the [isolated candidate](batch-fix.md). The shared runtime is unchanged.

## Failure and fix

The verifier batched both slots, but the draft context evaluated their noise
blocks in successive microbatches of the same shape. The sampler graph
builds all chains to keep its topology stable. Only the active chain outputs
were marked live through readback. GGML could therefore allocate the same
scratch address to successive inactive candidate IDs once their scores
had consumed them. Its allocation plan checks node counts and sizes and
could reuse that layout when a different sequence became active.

On the first failing B2 pair, slot one's three raw projection rows had
distinct winners 66, 198 and 1022. Their candidate ID tensors all had the
same CUDA address. All three returned 1022. The score tensors and input
views were distinct. With the patch, all three ID addresses differed and
each ID matched its original row. The patch marks inactive chains' result
tensors as outputs as well, preserving their lifetimes across allocation
reuse. Only the active rows are computed and copied back. This also
explains why turning off CUDA graph capture alone did not help.

The diagnostic build synchronized after sampling, copied the full stock
projection to the host and compared each row's argmax to the ID at the
largest returned score. The pair plus warmup produced 378 draft positions
per selector before the fix. Greedy had 47 aliased three-row blocks and
89 incorrect IDs, top-k had 46 and 87. Both selectors ran on CUDA.
Afterward each had zero aliases and zero wrong IDs in 297 positions.
Higher acceptance reduced the number of calls. The two fixed traces
recorded 43 and 42 full two-slot verification batches respectively.
CPU selection at p-min 0.000001 passed the same control pair.

## DEV checks

Replayed the [original NVFP4 panel](nvfp4-baselines.md#concurrency)
against the saved external B1 target tokens, content and stop fields,
and each drafter's B1 proposed and accepted counts. Stock used the
381 MB Q4_K_M drafter, depth three, greedy backend selection, p-min zero,
F16 KV, 32K total context, separate KV, isolated prefill, vector decode,
consistency 32, no prompt reuse and cache RAM zero. Each width used the
same 64 common prompts plus eight long inputs, cap 128. B1 used B2's
long cases. The table counts requests with different draft counts.

| Slots | Unpatched | Fixed | Longest input |
|---:|---:|---:|---:|
| 1 | External reference | 0/72 | 14,801 |
| 2 | 28/72 | 0/72 | 14,801 |
| 4 | 42/72 | 0/72 | 6,736 |
| 8 | 57/72 | 0/72 | 2,486 |

All target signatures matched, including the fresh negative control.
Every mismatch was above slot zero. Fixed stock accepted 5,059 of 9,040
proposals (55.96%) on the common cases at each width, up from 16.28%
at B8. W1_M, published WSP and derived WSP 65K each passed 14 more
checks, mixing one 209-token input with long cases at each concurrent
width. All 42 matched the external B1 signatures and their own B1 counts.
The logs confirmed binary FFNs on all three arms and packed CUDA
projections only on WSP.

The same 127 requests failed as in the prior study. The exact bad
counts varied on 35 of them. In the six-pair regression, all 24 solo
requests passed on the unpatched build. With both orders active, slot
zero passed 12/12 and slot one failed 11/12. Fixed greedy and GPU top-k
(p-min 0.000001) each passed all 48 requests, with 481 full verification
batches each. The greedy log recorded 6,528 backend token selections.
Top-k returns candidates for host policy evaluation. The separate
address trace verified CUDA candidate generation for both selectors.

## Stock throughput

Two untraced passes used the 64 common cases and reversed prompt and
width order. Startup and the 24-token warmup were excluded. Each cell
covers 128 requests. Aggregate throughput divides output tokens by summed
wave wall time from the first HTTP start to the last finish. Median
and p95 are full per-request latencies. All clients in a wave overlapped.
All 512 responses matched B1 outputs and counts, with 16,370 output
tokens at each width.

| Slots | Pass 1 tok/s | Pass 2 tok/s | Combined tok/s | Median / p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 331.1 | 332.4 | 331.8 | 377 / 494 |
| 2 | 391.3 | 389.9 | 390.6 | 614 / 768 |
| 4 | 414.3 | 416.1 | 415.2 | 1,132 / 1,361 |
| 8 | 420.9 | 422.6 | 421.7 | 2,214 / 2,646 |

These are standalone stock timings. No other model was retimed alongside
stock. Keep cross-run comparisons descriptive. This checks greedy text
completion at depth three on this GPU with these prompt lengths and
settings. Sampling, prompt reuse, other backends, other graph topologies,
continuous arrival under load and peak memory impact remain unqualified.

## Reproduction

On the original host from a BitDraft checkout, use a new directory and
job name per run. The two existing patches reproduce the isolated build
with its optional batching diagnostics. The stock patch is the only new
change for the fixed server. The [regression](../../tools/stock_slots.py)
uses the original B1 receipts, checks that both slots were active during
verification and exits unsuccessfully on any signature or count change.
Omit the stock patch to reproduce the failure.

```sh
set -eu
A=/home/philip/BitDraft/artifacts
B=$A/batch-fix-1227
N=$A/nv-study-1227
R=$(mktemp -d "$A/stock-replay-XXXXXXXX")
J=slots-${R##*-}
JW="$HOME/.codex/skills/jobwatch/jobwatch.py"
git clone --no-hardlinks "$B/source" "$R/source"
git -C "$R/source" checkout --detach 1bdbc810a0d081965350e938fab5725a712ba6b8
git -C "$R/source" apply "$B/serving.patch"
git -C "$R/source" apply "$B/diagnostics.patch"
git -C "$R/source" apply "$PWD/native/stock-sampling.patch"
cp "$B/configure.sh" "$R/"
PY=/home/philip/BitDraft/.venv/bin/python
T="$PY -m tools.stock_slots $N $R/build/bin"
python3 "$JW" start --project bitdraft --thread "$CODEX_THREAD_ID" --job "$J" \
  --cwd "$PWD" --log "$R/check.log" --deadline 15m --stall 5m --inbox-only \
  --cmd "bash $R/configure.sh && CUDA_VISIBLE_DEVICES= ninja -C $R/build -j9 llama-server && $T $R/greedy && $T $R/top --top-k"
python3 "$JW" wait --job "bitdraft:$J"
python3 "$JW" done-check --thread "$CODEX_THREAD_ID" --repo "$PWD"
```

Jobwatch GPU tasks 917–921 cover build, control, candidate, regression and
timings. The retained README lists exact commands for the wider panel and
the diagnostic build. The fixed server used the combined source diff
`546b5b7e` and libllama `903f2c95` (SHA-256 prefixes). Recheck the saved
evidence from the checkout with the following commands.

```sh
P=/home/philip/BitDraft/artifacts/stock-concurrency-1227
source "$P/env"
python "$P/checkrefs.py"
python "$P/report.py"
(cd "$P" && sha256sum --quiet -c SHA256SUMS)
```

## Artifact disposition

Philip owns `artifacts/stock-concurrency-1227/`. Keep the source diffs,
private binaries, drivers, traces, HTTP receipts, timings and checksums
with the [input pins](nvfp4-baselines.md#artifact-disposition) through
the runtime decision. The original builds and inputs were read-only.
No reserved data, training, serving rollout or publication.
