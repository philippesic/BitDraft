# What did matching labels and updates leave unequal?

2026-12-29. The [weighting screen](prompt-weighting.md) compared two
ways to reduce the training budget. Its natural control kept 26% of
eligible windows and 42% of optimizer steps. Whether the combined caps
help or hurt against the full uncapped recipe remains open.

## What the optimizer saw

All rows use the same 967 responses across two disjoint training draws.
Each update averages up to 116 windows from one response. Even a handful
of windows can occupy a full step. The table counts a response as small
when it supplies fewer than 32 windows. Thinking includes all windows on
thinking-enabled prompts.

| Selection | Windows | Updates | Small responses | Thinking windows | Thinking updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every eligible min3 window | 414,037 | 4,075 | 22 | 21.66% | 20.02% |
| Matched natural control | 108,270 | 1,717 | 314 | 22.01% | 13.80% |
| Prompt cap of 128 alone | 112,782 | 1,764 | 22 | 7.94% | 7.94% |
| Prompt cap 128 and unclosed cap 32 | 108,270 | 1,717 | 22 | 4.11% | 5.42% |

Only the second and fourth rows formed the trained pair. The other two
are counts reconstructed from the same teacher replay. Removing just
the 32-window cap would still leave thinking well below its original
share. Across the trained pair, windows from unclosed responses fell
from 17,932 to 1,504. Windows anchored at or beyond the reasoning
close fell from 1,544 to 1,414.

The 314 small responses in the control supplied 2,249 windows and
received 18.52% of the summed learning rate multipliers. Under the caps,
those **same 314** supplied 29,198 windows and received 26.92%. Only
22 still qualified as small. Together those 22 received 1.24%.

Tools covered 3,415 distinct scored positions in the control and 8,184
under the caps. Their share of the schedule rose from 5.68% to 6.56%
on draw one and fell from 5.35% to 5.10% on draw two. The trainer clipped
gradients on 3,179 of 3,200 updates with interval telemetry. Another
234 steps fell outside complete intervals. Schedule shares alone cannot
tell us how much each response changed the parameters.

## How close can we get to proportional sampling?

Compare each response's selected share of all windows with its share
before thinning. Half the sum of the absolute differences measures
the fraction of windows that would need reallocating to reach exact
proportions. Smaller is closer. Entries give draw one and draw two.

| Allocation | Observed | Feasible example | Lower bound |
| --- | ---: | ---: | ---: |
| Matched natural control | 11.25% / 10.81% | 4.47% / 3.98% | 4.36% / 3.74% |
| 30% thinking prompts | 3.49% / 3.74% | 0.20% / 0.13% | 0.19% / 0.13% |
| 60% thinking prompts | 2.74% / 2.92% | 0.12% / 0.04% | 0.10% / 0.004% |

Each example keeps every response, respects available windows and
matches the original total window and step counts per draw. The lower
bound sums the cheapest necessary crossings of 116-window step
boundaries from exact proportional quotas. The example minimizes
incremental squared deviation divided by quota when assigning steps,
then adjusts counts within those step limits. Even fixing the original
steps **per response**, a second construction cuts the control's small
response count from 314 to 22 at distances of 6.93% and 6.33%.

These are feasible counts only. No alternative was trained. Before
repeating the comparison, match reasoning and final-answer exposure
separately and inspect windows per update and distinct scored positions.

## Artifact disposition

On revision `d0542b83`, reconstructed all 20 plans using
`TrainingCorpus.group`. Independent reconstruction matched all plan
hashes, the weighting logs and all six bounds. Checked the lower bound
on 87,808 small allocations. Philip retains the original banks, plans,
checkpoints and private checks through the 1.3 data decision.

Under `artifacts/foundation-1228/morning/`, verify `counts.sha256`,
`allocation-review.sha256` and the linked digest lists from the repo
root. With the project Python, repository on the import path and CUDA
hidden, run `exposure_schedule.py`, `loss_budget.py`, `unthinned.py`,
`aggregate_counts.py`, `feasible_counts.py`, `verify_counts.py`,
`matched.py first12`, `clip_audit.py first12` and the single-core
`allocation-review/review.py`. The inputs remain under
`artifacts/foundation-1228/lead/shortfall-check/mix-ready/`.
