# Matching short verification batches to greedy decoding

Use an isolated runtime after the [CPU](../cpu/README.md) or
[Metal](../metal/README.md) installer and before the build. Set CPU or METAL
only for backends installed in the tree. For a combined build pass both in
one invocation. The hashes guard the exact tested source layout.

```sh
cmake -DRUNTIME="$runtime" -DCPU=ON -P benchmarks/verification/apply.cmake
```

For Metal alone, substitute `-DMETAL=ON`. Unset BITDRAFT_METAL_STABLE.
Set `BITDRAFT_VERIFY_MV=1` only on the speculative server and compare
against a fresh target-only server. On CPU, also set BITDRAFT_CPU=1 and
pass `--no-repack --device none -ngl 0 -ngld 0` to the speculative server.
Keep the same target options on the reference server. Compare token IDs,
including stop positions. Any value enables each switch, including zero.

## What changes

The single-slot, depth-three experiment uses a 32-layer target. The graph
builder marks batches of two to four tokens with an output for every token.
The four-token prompt tail has only one output and keeps its usual arithmetic.
The last operator parameter word carries a private marker in this pinned
runtime. Other fully scored short batches on 32-layer models also satisfy the
test. Do not rely on it for multiple slots, deeper speculation, prompt scoring
or different models.

Metal routes eligible products to the vector dispatch used for one token.
CPU skips the tiled and llamafile matrix paths and selects single-row dot
products. For long contexts the CPU attention kernel normally partitions the
key/value history between workers only for one query. The experiment visits
each marked query and its mask slice with that partition and reuses the
existing scratch buffer after a thread barrier. At a 256-token cache
boundary, a query can see a longer padded history than it would see by
itself. With a single contiguous FP16 mask, the CPU excludes whole trailing
blocks of masked keys before deciding how to split the history. This keeps the target path
unchanged and preserves the order of partial sums within a query.

BITDRAFT_METAL_TRACE logs the vector branch as `bitdraft-metal stable`.
BITDRAFT_CPU_TRACE logs `bdverify` for changed products and `bdsplit` for
split attention. The bdtrim event records a shorter padded history. Check that these events are absent in the control and turn
tracing off for throughput measurements. See the
[serving results](../../results/serving-followup/result.md) for limitations.
