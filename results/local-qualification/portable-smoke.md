# NVFP4 staging and restart

2026-12-27 on the RTX 5080. Moving a staged run after writing and again
before resuming preserved the teacher, ordered IDs, fused corpus and final
GGUF. Use [relative references](../../docs/training.md#moving-a-staged-run)
for new runs. The original seam test failed at the moved shard receipt.
Absolute paths could also silently select files at the old location when
that directory survived a copy.

## Inputs and execution

- Two greedy, non-thinking Orca Math records from the archived 192-row
  TRAIN pilot in `broad-1227/data`, IDs ending in `b5e2b18233e76ef3`
  and `18f8d8a102b1462d`. Checked against 65,610 protected identities and
  excluded the reserved calibration records. No fresh bank consumption.
- [Pinned NVFP4](nvfp4.md) `5447bdb8`, patched v14, stock baseline
  `83586a63`, BF16 source `18cefa06`. The new template `a4aee8af`
  reproduced both prompt token hashes. Requantizing the tied Q6_K table
  produced Q4_K codes `1cc326b9` and vocabulary GGUF `b8625205`.
- One slot, context 1,024, batch 512, consistency 32, cache RAM and
  context checkpoints zero, speculation off. One row per shard, 24 tokens
  per answer. Both stopped at the cap. The relocated writer recovered
  both shards in order. Neither request tested an EOS stop.
- Replay in chunks of 32 matched all 48 generated tokens. Direct capture
  and writer replay matched all 50 greedy labels and all 16 FP16 tap
  files. The agreement tool refused cross-route provenance. The writer
  adds the source key to aliases and binds a compact bank row and shard.
  Direct capture stores the full source and has its own metadata. Replaying
  the direct corpus passed both identity checks and reproduced every
  label and tap byte. Keep these provenance checks separate.
- CUDA fusion reduced 4,833,280 bytes to 604,160 with a worst relative
  L2 error of 0.000210. Fused manifest `d551615c`, recipe `6fd5a002`,
  recompute, uncalibrated, default constant rates, seed 8101, min3,
  four slots, 32 windows maximum. Two updates covered 46 windows and
  138 scored labels. The full run recorded 36 TF32 calls and 36 sign
  recomputations. A new process restored update one after relocation
  and recorded 18 of each for the remaining update.
- The final loss was 5.688172340393066 in both runs. All 116 saved model
  entries, 312 optimizer tensors, CPU and CUDA RNG, gradient norm, cursor
  and label clocks matched. The 118-tensor GGUFs were byte-identical at
  542,373,856 bytes, SHA-256
  `aa965601b20f42905bdff9bdad6029026044b6d6f2e06a31aab673d9dd2f479f`.
  After relocation, 157 reference checks resolved to 113 distinct local
  files and passed. Timing fields were excluded from checkpoint equality.

A CPU follow-up on the moved files with the final code revalidated the
writer, resume pins and both training records. Re-fusion on CPU reproduced
the per-record metadata but changed 1,207 of 302,080 FP16 values relative
to CUDA. Maximum absolute difference was 0.0078125 and relative L2 was
1.45e-5. The CPU corpus digest was `792238bf`. Transfer the original fused
files for exact resume. Re-fusion on a different device creates a new input.

This tests short-context correctness. It does not qualify calibration,
long contexts, sampled generation, native serving of this export, quality,
throughput or an independent host. The GPU run preceded the final refactor
of reference serialization and capture resume checks. CPU seam tests cover
the final code, including a relocated fused mixture and changed pins.
After integrating the split protections, a CPU read-back of the moved
writer, fused samples, checkpoint states and exports passed all 157
reference checks. The integrated reader requires content pins for both
legacy absolute and new relative shard receipts.

## Artifact disposition

Philip owns `artifacts/portable-smoke-1227/` (19.7 GiB). Retain through
the next pipeline decision, including the original failing test log,
GPU patch, jobwatch logs for tasks 885 and 890, relocated stage,
checkpoints, exports and verification receipt. No prior evidence changed.
To reproduce with the project interpreter and checkout on PYTHONPATH,
run `stage.py NAME` in that artifact directory with a new name. Queue
`capture.py NAME` then `train.py NAME-writer` with jobwatch in the GPU
group, expandable segments, one OMP and MKL thread and two- and
three-minute command limits respectively. Run `verify.py NAME-writer-moved`
on CPU. New shard hashes include elapsed time. Compare each restart
against the uninterrupted run from its own immutable shards.
