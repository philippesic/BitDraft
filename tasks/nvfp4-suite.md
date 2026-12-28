# Compact NVFP4 suite

## Goal

Freeze a separate 1.3 measurement suite and test its precision and caps.

## Authorized

Philip, 2026-12-27 via the parent thread. Local 5080 only, published controls,
no QAT, runtime changes, publication or push. Keep gate v1 intact.

## Done when

Audited frozen inputs, reproducible validated runner and report, disjoint DEV
caps, paired uncertainty, independent size validation, checks and disposition.

## State

Implementation agent, 2026-12-27. Preflight on a33d3752. Test the 110/24/66/16/24/30/72
design plus 32 concurrent inputs against 3 pp acceptance and 3% relative speed
error general and 5 pp / 5% separately elsewhere (95th absolute, 10k draws).
Use independent fixed reference controls and counterbalanced repeats. Recheck
eight CUDA cases on fixed 546b5b7e then pilot two or more seeds and all arms.
Require proposals and native logs only for draft, exact greedy and B1 counts,
WSP packed marker only on WSP, valid rendered inputs and overlap. Stop on any
failure, OOM, stalls >4 min, or unexplained <75 tok/s short decode (prior
target 229 tok/s, stock 355, binary 380, sampled 177–236, long prefill
separate). Expect >2 requests/min even at long caps. Reassess after pilot
and before two further GPU hours. No outcome-based ID or candidate selection.

Tasks 922–924 passed. Fixed CUDA 8 × 10k, 52 histories, four arms ×
9 disjoint DEV inputs at cap 128. All 18 greedy draft matches, three live
seeds, stock 660/1213, W1_M 649/1244, WSP 642/1265, target zero. Short
greedy 216/390/399/398 tok/s, sampled 166/201/212/207 respectively.
Kernel and library checks passed. Expect about 30–45 minutes for 186 DEV
cap requests per arm, 8–12 minutes batch, 55–70 minutes public + repeats,
90–125 minutes reference. Stop if first 10 requests exceed 4 min. Check
exactness and progress after DEV and again before reference. Estimate
precision directly with held-out 632 controls and stratified 10k draws.
The dry roster needed fewer codes due to duplicate rejection. Freeze 16
per general and 10 per thinking category on the independent side. No
changes to the 342 or concurrent 32. Pinned roster 552f0083.

## Next

Run all four DEV arms, batch and public checks, then reference validation.
