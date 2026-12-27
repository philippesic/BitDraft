# Local trainer and v14 qualification

2026-12-27 on the RTX 5080. Engineering checks on top of `df39a47c`.
Keep the original trainer as the default and v14 local. The replacement
screens remain useful for prioritizing experiments. Before long QAT,
qualify the host or use an independently verified machine.

## Host integrity

Direct reads of all four archived copies reproduced all hashes and all
597 changed bytes from [the two incidents](../binary-screen/result.md#input-integrity-incident).
The nine affected file pages had changes in the same two 64-byte lines
at offsets 0xc40 and 0xcc0. The eight draft pages were 16 KiB apart.
Across the two models, 575 of 576 bytes in the upper halves of 32-bit
words in those lines changed. A simple copy of aligned words from other
parts of the models did not explain the data. The loader mapped the
originals read-only. Direct disk reads matched the original pins.

The available kernel journals, filesystem and PCIe counters identified
no cause. Memory controller telemetry was unavailable. The offset pattern
suggests a shared fault and cannot identify a component.

On December 27, a 36.5-second CPU check read the affected target and
drafter twice in opposite orders. Buffered, direct and mapped reads
matched all 12 original file hash checks and 5,762 block comparisons.
The checker rejected both archived faults, three agreeing but incorrect
views and a short read. NVMe SMART showed no media errors, error-log
entries or critical warnings. The 94 lifetime unsafe shutdowns across
117 power cycles have no timestamp linking them to either incident.

Two more cycles during reference training matched all 5,762 blocks
per view against the original model data. All four scans overlapped
GPU activity above 50%. No new telemetry errors surfaced. The original
faults remain unexplained. Verify memory at known-stable settings offline.
Retain all views on any discrepancy. No reboot or host setting changes.

## Trainer

Use the [training modes](../../docs/training.md#binary-update-modes) to
run the guarded binary update or recompute signs during backward. The
[overnight timings](../binary-rehearsal/result.md#speed-and-memory)
measure the experimental implementation. The checks here test equivalence
of the maintained implementation. They do not establish full-run speed.

The original 32 × 8 TRAIN calibration took 37.41 s with reference search
and 18.92 s with device search. Each reproduced all fitted tables and
the original fitted-value digest `35d1a572`. Bounding the result reproduced
the 425,033,228-parameter initializer `3599228d`. Timings cover one pair.

With PyTorch 2.14.0+cu130, seed 8101, min3, half peak rates and this
initializer, we replayed nine prescribed updates per mode. They used
26 pieces, up to seven per update, up to 116 windows and anchor 16,409.
The recompute run saved at step two, cleared the weights and restored
with a new trainer in the same process. Each accelerated mode made 468
TF32 forward calls and 1,560 deferred checks. Only recompute regenerated
signs (468). Reference counters stayed at zero. IEEE mode was restored.

All losses and norms, final gradients, weights (`9c842358`) and Adam
state matched, covering 104 trainable tensors. Peak allocation was
13.99 GiB for reference and guarded, 12.50 GiB for recompute. A prior
development check also passed from an uncalibrated start at full rates.
Input pins matched before and after each run. The final checks used
the maintained code without replacing model methods.

The fresh-process rehearsal at `1e5bc4e1` used 16 Q4_K_M TRAIN pilot
records, 63 updates and 18,996 scored labels. All 45 input pins passed.
Both accelerated modes resumed after update 44 with the seven-piece
anchor at 16,409. Their traces, final weights, gradients, Adam state and
RNG matched reference. Each mode made 1,494 TF32 calls across the run,
with zero in reference. Only recompute regenerated signs (1,494).
Each resumed full and 65,536-token GGUF matched its uninterrupted
counterpart byte for byte. Training peaked at 14.11 GiB for guarded
and 12.53 GiB for recompute, rising to 13.74 GiB for recompute including
checkpoint and export. Repeat with the chosen NVFP4 recipe and test
native serving on the larger bank.

## Local v14

Local branch `bitdraft-runtime-v14-local-1227` at `1bdbc810` is based
on `76617d22`. A separate build carries per-sequence row recency, overflow
accounting, a check for insufficient unpinned input rows, and a warp
barrier before WSP spike correction. Original binaries are unchanged.
The CPU oracle reproduced 57,180 membership, 5,894 overflow-count and
1,662 mask errors in the original. The fix passed 250,765 cache and
580,608 mask checks, including the pinned-input corner case.

The unpack oracle had zero differences over 283,115,520 half values
in 18 real matrices, with three poisoned fills each. With normal serving
checkpoints, consistency 32 and cache RAM zero, all 15 single-slot
speculative responses matched the same-build target on tokens, text
and stops. The target also matched the overnight reference. The packed
WSP, binary FFN and compact shortlist paths ran only with the draft.
Both deliberate overflow warnings fired. No HTTP speed claim.

At four slots all four isolated requests matched, but 6/8 independent
client requests and 1/20 grouped requests differed. On the grouped
failure the draft matched the prior single-slot target. The four-slot
target diverged on generated token 33 of prompt 17. Repeating the
same four direct requests changed two target-only responses. Batching
and scheduling remain suspects. Trace prefill, verification and rollback
before attributing a cause or qualifying multi-request serving.

## Artifact disposition

Philip owns the local evidence. Keep `artifacts/host-1227/`,
`artifacts/host-followup-1227/` and the
[incident snapshots](../binary-rehearsal/result.md#artifact-disposition)
through resolution of the host problem. Retain `artifacts/integration-1227/`,
`artifacts/trainer-followup-1227/` (39 GiB, including reproduction notes
and timing alignment with `host-followup-1227/trainer_20261227_144412/`),
`artifacts/runtime-fix-1227/`, both v14 revisions and their pinned inputs
through the next trainer and runtime decision. No prior evidence retired.
With the repo on PYTHONPATH, use the project interpreter on `cal.py`
and `final.py` in the integration directory. They use expandable segments,
15 GiB and the original TRAIN inputs. The runtime directory contains
`inventory/runtime.json`, `cpu-check.sh`, `verify.sh` (pass a fresh output
name), `gpu/summary.json` and `gpu/review.log`. Serialize GPU checks via
jobwatch. See `artifacts/host-1227/README.md` to rerun the read-only audit.
