# What the 20 data fits verified

December 29, 2026. All 20 local data fits reached their exact training
budgets and produced distinct exports. Keep the results for comparison.
Leave memory headroom and the clipping threshold open for the production
rehearsal.

## Execution

The two draws used seeds 8101 and 8102 respectively. Each trained six
core variants, one human follow-up pair and one weighting pair. Within
each such comparison the number of supervised labels and optimizer
updates matched exactly. Across the 20 fits we verified 10,458,024
label occurrences, 35,672 updates and zero time in failed updates.
Data draws and training seeds changed together. The earlier six
[admission fits](recipe-admission.md) are separate.

All fits used four slots, a minimum of three labels and a logical limit
of 116 windows. Actual execution split 4,657 updates into multiple
pieces, with up to eight pieces per update and 42,717 pieces total.
Recorded successful updates took 7,002 seconds combined. The input
sampling timer measured 3.35 seconds. It excludes setup, transfers
outside that timer, logging, backups and export. The aggregate update
rate was 1,494 labels/s on the 5080.

## Two checks for scaling up

The norm limit of 1.0 affected 34,757 of 35,200 logged updates.
The remaining 472 fell outside the 100-step reporting intervals, so
the full-run fraction lies between 97.43% and 98.76%. The average
multiplier in logged intervals was 0.46. Even the last three intervals
of each fit had at least 289 of 300 updates clipped. This matters when
comparing learning rates or changing batch construction. The counts
alone cannot tell us whether another threshold would improve acceptance.

Every fit logged a CUDA allocator mapping warning near finalization.
A 24-message CPU check reproduced the PyTorch logger's use of wall
clock seconds with monotonic fractions. After correcting for the
difference, all 20 warnings fell an estimated 47–66 ms after checkpoint
replacement. The 60% thinking run in draw one had an additional
warning about 85 seconds earlier. Logs show up to 14.15 GiB allocated
and 14.75 GiB reserved at reporting points. One warning reported only
12.06 MiB free. Timestamps locate the pressure approximately. The
successful updates and exports establish recovery in these trials.

## Artifact disposition

Philip retains the inputs, checkpoints, exports, logs and verification
receipts through the 1.3 decision. Under local `artifacts/foundation-1228/`,
the 20 fitted models are in `lead/shortfall-check/mix-ready/`. See
`core-live-v4/`, `core-rest-v4/`, `human-live-v4/` and `weighting-live-v4/`
for logs and receipts.

At revision `2bc97904`, verify `morning/fit-health.sha256` from the repo
root. Use the project Python with the checkout on the import path and
CUDA hidden. In `morning/`, run `matched.py all`, `clip_audit.py all`,
`memory-audit.py`, `phase.py`, `health.py` and `pressure/evidence.py`.
Time localization relies on original file timestamps and the Pacific
time zone. All raw evidence remains available locally.
