# The M3 Max runs BitDraft, but greedy output depends on the Metal kernel

All 18 one-bit projections matched the scalar reference. In the server, both
one-bit drafters and the four-bit control diverged from the default target on
the same requests. Changing short matrix products restored agreement within
the test configuration and changed one target-only response.

## Outcome

2026-12-15, M3 Max on battery. Each cell gives decode tokens/s and then
tokens/s including prompt processing and local HTTP. Divide total predicted
tokens by total time for each run. Default order ran down the table and then
back up. The vector run used target, general one-bit, four-bit, then pack.

| Arm | Default forward | Default reverse | Short vector products |
| --- | ---: | ---: | ---: |
| Target | 68.30 / 51.64 | 62.47 / 45.96 | 32.52 / 25.31 |
| Four-bit, 64k | 104.56 / 68.99 | 99.63 / 63.08 | 44.69 / 34.36 |
| General one-bit, 64k | 103.88 / 65.64 | 101.79 / 64.44 | 42.27 / 32.02 |
| ReAct one-bit, 16k | 117.97 / 70.48 | 117.90 / 70.43 | 57.23 / 41.81 |

Default target repeats matched 12/12 (1,022 tokens). All six speculative
runs matched 10/12 (1,051 tokens), first differing on 0002 at index 66 and
0004 at 20, zero-based. With the vector switch, all three matched 12/12
(1,051 tokens) against that target. Only 11/12 matched the original target,
with 0002 still different. The pack accepted 745/868 draft tokens versus
707/983 for general one-bit and 708/980 for four-bit in the vector run.

## Scope and limitations

First 12 ReAct evaluation rows from the [pack screen](../pack-screen/result.md),
greedy, up to 96 tokens. No heldout24. The pack combines domain training and
a smaller shortlist. These runs cannot separate their contributions. The
general drafter missed the planned 2% lead over four-bit. The vector run
was a single later pass with a much slower target. Power and order were
uncontrolled. Do not infer a kernel cost or sustained speedup across runs.

## Decision

Keep the Metal backend experimental and the vector switch opt-in. It can
affect short prompt batches as well as verification. The shared failures
point to batch arithmetic, without establishing an exact cause. On just
the two failures, forcing matrix multiplication even for one column also
matched its own target but target decode fell to 22.05 tokens/s. Discard
that variant. Neither approach qualifies as a transparent replacement.

## Evidence and reproduction

[Per-request records](requests.csv) include greedy token hashes, first differences
and counts. Exact compares to the first target of each panel. Default exact
compares to the first default target, truncated for the 32-token trace.
The two tie panels are traced diagnostics on the failures only.
[SHA-256 identities](result.json) cover inputs, final edited files relative
to ggml/src, final binaries and local harnesses. The initial Metal library was
1884c1e4ed89bd38746d4ba7fd74f88b8d53eefcfe86321eafb8493388ca900f.

Use the [build and check instructions](../../benchmarks/metal/README.md).
The measured tree was artifacts/phase1-speed-packs/runtime-pack/source
with pack loading enabled. The five edited files matched published v10
before editing. Applying the installer to those v10 files reproduced the
five final Mac hashes. A second application refused the modified source.
Stock v10 serving with the overlay was not tested.

Both direct and packed checks matched 1,806,336 codes and 2,644,992 outputs
each. In the one-request trace including warmup, general one-bit dispatched
306 packed projections and zero direct, reversed for direct expansion,
204 activation packs each. Both accepted 20/33 and matched target tokens.
The ReAct pack dispatched 270 packed projections. Target and four-bit
dispatched none. Trace logging was off for the rate table.

From the isolated Mac build directory with the named inputs, run the
retained screen.py with arguments below. The paired build predates the
optional vector branch. The driver starts a loopback server per arm,
uses one slot, context 8192, batch and microbatch 512, four CPU threads,
Flash Attention, F16 KV, draft depth three and no prompt caching. Exclude
one 16-token warmup on the final row per arm.

```sh
python3 screen.py traced 1 32 target one direct four pack
python3 screen.py paired 12 96 target four one pack pack one four target
BITDRAFT_METAL_STABLE=1 python3 screen.py stable 12 96 target one four pack
```

## Artifact disposition

Retain the original inputs and pack source under artifacts, and the harnesses,
build identities, diagnostic patches, logs and raw responses in ignored
artifacts/apple-serving-01 for parity investigation. The source and checks
are tracked under benchmarks/metal. Removed temporary Mac build and input copies after verifying checksums. Exact timing and binary reproduction
are not guaranteed. No release files changed.
