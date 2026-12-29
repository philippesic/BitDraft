# Should we cap training windows per prompt?

2026-12-28. Keep natural weighting as the control for 1.3. The combined
128-window prompt cap and 32-window unfinished-reasoning cap cost
2.37 percentage points of acceptance on thinking prompts. Tools gained
7.19 points and agentic tasks gained 2.84. Test whether we can preserve
those gains at a fixed reasoning budget before adopting a cap.

## Short DEV comparison

RTX 5080, Qwen3.5-4B NVFP4, one request at a time, draft depth three,
128 output tokens maximum. Each pair used the same training records,
calibration, optimizer, schedule and budget. Draw one had 484 active
records, 54,128 windows and 861 updates. Draw two had 483, 54,142 and
856. One short response could not supply three labels in either arm.

The table shows capped minus natural acceptance in percentage points.
Each speed is total output tokens divided by total HTTP seconds across
the two draws. The last column is the geometric mean of the two
within-draw speed ratios, expressed as a change.

| Scenario | Families | Draw 1 | Draw 2 | Mean | Natural tok/s | Capped tok/s | Speed change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| General | 53 | +0.05 | +1.22 | +0.63 | 292.31 | 295.50 | +1.09% |
| Thinking enabled | 12 | −2.08 | −2.66 | −2.37 | 395.70 | 388.54 | −1.81% |
| Agentic | 23 | +4.93 | +0.74 | +2.84 | 136.15 | 138.09 | +1.42% |
| Sampled | 65 | −0.44 | −0.23 | −0.33 | 220.38 | 220.53 | +0.07% |
| Tools | 40 | +8.87 | +5.51 | +7.19 | 387.05 | 405.58 | +4.78% |
| Multi-turn follow-up | 27 | +0.81 | +0.80 | +0.81 | 257.04 | 262.77 | +2.22% |
| Structured | 29 | +0.93 | −0.16 | +0.39 | 193.10 | 192.39 | −0.37% |

The first three scenarios were primary. Sampled decoding reused the
general and thinking families at three sampling seeds and passed its
regression checks. Tools, follow-ups and structured tasks are exploratory.
The 13 overlapping cases with at least 8,192 input tokens gained 1.52
points and 0.29% in speed. Their small number leaves the formal long
check open. The subsequent [longer-output test](long-greedy.md)
retained the tool gain and reduced the thinking deficit.

## Interpretation

The [allocation audit](weighting-audit.md) found that matching the
reduced budget gave 314 control responses fewer than 32 windows each.
Only 22 were that short with all eligible windows. The effect against
the full uncapped recipe remains unknown.

The cap cut thinking windows from 22.27% to 4.02% on draw one and
21.74% to 4.20% on draw two. Tool windows rose from 977 to 3,161
and 583 to 2,951. Each arm used three labels per window, but overlapping
windows meant the capped runs covered about 9.5% fewer distinct target
positions. The experiment cannot isolate prompt weighting from the
unfinished-reasoning limit or the resulting topic mix.

All 12 thinking prompts reached the generation limit on both draws.
Dropping any one family left a thinking loss of 1.60 to 2.72 points,
an agentic gain of 2.18 to 3.21 and a tool gain of 6.89 to 7.45.
The adjusted thinking acceptance interval was −5.21 to −0.14 points.
The corresponding speed interval ran from −3.82% to +0.06%.
Agentic speed rose 3.07% on draw one and fell 0.20% on draw two.

The independent check used 100,000 paired percentile resamples of
prompt families, keeping both training draws and all sampling seeds
together. It stratified by category except on follow-ups, which had a
singleton category. The primary intervals adjust for six comparisons
and three primary scenarios. They describe prompt variation conditional
on the two trained pairs. Training subset, seed and serving order
changed together. Recheck borderline effects on fresh groups.

## Artifact disposition

Philip retains the four checkpoints, exports, training inputs and private
receipts through the 1.3 data decision. Jobs 1054 and 1055 trained
the models. The pilot verifier needed a tuple handling fix after the
fit succeeded. Validation resumed from the existing checkpoint.
Job 1058 took 1,644 seconds for 12 evaluation sessions on revision
`dd48ea2b`. No cleanup. The target ran first. Drafter order reversed
on draw two. All 32 drafter launches used the fixed 65,536-token
shortlist and direct W1_M kernel. Neither ran on the 16 target
launches. Cache RAM was zero and decode consistency was 32.
All 736 greedy drafter responses matched target tokens and stops.
The 1,170 sampled requests used the qualified CUDA sampler.

From the project root set `B=artifacts/foundation-1228`,
`S=$B/mix-score-v4` and `V=$B/lead/mix-score-review`. Check
`$V/weighting-approved.sha256` and `$V/weighting-results.sha256`
with `sha256sum -c`. Run `.venv/bin/python "$V/verify_scores.py" weighting`
to recompute the table from `$S/sessions-weighting/`. Preserve
`$S/prepared-weighting/`, `$B/weighting-live-v4/`, the training runs
under `$B/lead/shortfall-check/mix-ready/`, and the original replay,
runtime, fixed sidecar and DEV inputs with those records.
