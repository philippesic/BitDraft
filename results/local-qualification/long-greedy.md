# Which short-screen results held up at longer outputs?

December 29, 2026. Keep three-label admission, mixed teaching and natural
weighting as controls. **Retest the caps at full exposure.** The tool and
agentic gains survived. The early thinking loss became much smaller over
whole answers. A move from 30% to 60% thinking prompts bought just 0.08
additional points on thinking and cost 0.50 on general requests. Defer
60% as the general default. None of these measurements promotes a model.

## Greedy results

Each cell gives the acceptance change in percentage points and the percent
change in complete-request throughput. Compare only within a row. Each
arm has two fits. Average accepted/proposed differences equally across
fits, and combine ratios of total tokens per HTTP second geometrically.

| Training change | General | Thinking | Agentic | Tools |
| --- | ---: | ---: | ---: | ---: |
| Matched min3 vs full15 | −0.04 / −0.43% | −0.13 / −0.72% | +1.56 / +0.96% | +0.75 / +0.74% |
| All min3 vs full15 | +0.38 / +0.24% | −0.38 / −0.53% | +2.24 / +0.81% | +0.80 / +0.90% |
| All vs matched min3 | +0.41 / +0.67% | −0.25 / +0.18% | +0.69 / −0.16% | +0.05 / +0.16% |
| Both caps vs natural | +0.33 / +0.77% | −0.16 / +0.02% | +2.67 / +1.44% | +6.34 / +4.85% |
| History vs issue only | +0.01 / −0.03% | −0.85 / −0.79% | +0.03 / −0.06% | +0.50 / −0.39% |
| Greedy vs mixed teacher | +0.01 / +0.09% | +0.22 / +0.02% | +0.81 / +0.39% | −0.29 / −0.11% |
| Thinking 30% vs 7% | −0.22 / −0.26% | +1.18 / +1.11% | −0.59 / −0.18% | −1.32 / −0.87% |
| Thinking 60% vs 7% | −0.72 / −0.51% | +1.25 / +1.57% | −1.00 / −0.43% | −1.90 / −0.95% |
| Legacy follow-up vs core | +0.04 / +0.15% | +0.64 / +0.75% | +0.28 / −0.09% | −0.06 / −0.02% |
| Thinking 60% vs 30% | −0.50 / −0.25% | +0.08 / +0.46% | −0.41 / −0.24% | −0.58 / −0.07% |

- **Admission.** The agentic intervals were +0.06 to +3.26 points for
  [matched min3](recipe-admission.md) and +0.27 to +4.19 for all min3
  against full15. The two seeds reused one training draw. The difference
  between the min3 variants spanned −0.89 to +2.25. The extra training
  in all min3 has no clear incremental win.
- **Weighting.** The [128 windows per prompt and 32 for unfinished
  reasoning](prompt-weighting.md) gained 7.10 and 5.58 points on tools
  across draws, with a joint interval of +3.57 to +9.86. Agentic gains
  were +4.78 and +0.56, jointly +0.80 to +6.12. The two groups of agentic
  prompts sharing passages gained 3.74 and 1.56. Tools were exploratory.
  Throughput on tools rose from 429.69 to 450.55 tokens/s.
- **Budget.** Both weighting arms used 108,270 training windows versus
  409,331 for each [core recipe](training-exposure.md) across draws.
  The separate core control reached 453.49 tokens/s on tools. This cannot
  establish whether either cap would help the full-budget recipe.
- **Thinking.** The 60% recipe lost general acceptance on both draws,
  with a joint interval of −1.29 to −0.03. The corresponding thinking
  gain spanned −0.36 to +2.64. For the 60% vs 30% comparison the two
  thinking estimates were +0.25 and −0.10. See the [short comparison](core-data.md).

## How much does length change the decision?

The 128-token screen agreed in direction on 33 of 40 comparisons. None
of seven reversals exceeded one point on both sides. Fourteen short
comparisons already differed in direction between fits. Two effects
moved at least one point. Neither shift cleared the adjusted interval.

A one-point cutoff on a **single** short fit would have missed one of
eight readings corresponding to the four positive longer results. The
miss was +0.74 agentic for the combined caps on draw two. A half-point
cutoff advanced all eight plus 18 other readings. Averaging the two
short fits first, a one-point cutoff advanced seven comparisons including
all four positives. A half-point cutoff advanced eleven including the
same four. The 35 unresolved longer comparisons could still include real
effects. These comparisons share controls and prompts.

Use a half point to prioritize a second look after one fit. Retain a
sample of near misses and separate guardrail failures. The original
rejection of the combined caps for thinking remains on record. It was
the only rejected decision with a positive adjusted longer effect on
a prespecified primary panel, agentic.

On thinking prompts the penalty from the caps moved from −2.37 to
−0.16 points, a +2.21 shift with adjusted bounds −0.10 to +5.12.
A retrospective decomposition attributes +2.18 points to within-family
acceptance change and +0.02 to the share of proposals per family, up to
rounding. Equal family weights gave +2.15. Extra accepted and proposed
counts beyond the short run gave a net +0.47 point difference. Verification
blocks can cross the boundary, so that last number only approximates the
suffix. Only two of 12 answers closed reasoning and 157 tokens followed
the closing markers. We still need coverage of final answers.

## Coverage and verification

The RTX 5080 served NVFP4 at B1, depth three, consistency 32 and zero RAM
cache. Twelve sessions with 78 launches verified 3,328 measured responses
on 128 existing DEV families. Greedy output tokens, endings, short prefixes,
activation and controls were checked. No new family was selected. Of 53
general, 12 thinking, 23 agentic and 40 tools, respectively 50, 12, 13 and
22 extended beyond 128. The new caps were 512 for the first three groups
and 384 for tools. This leaves the separate long-input guard open.

The pilot failed a requirement for at least one 512 stop. All 23 agentic
answers ended naturally by 454. Keep all 276 pilot requests. Before the
next generation, an amendment moved the hard-cap check to the scheduled
general panel. Every arm in both draws had 43 limit stops and 22 natural
endings there. No pilot rerun, case replacement or timing extension.

Intervals are 50,000 paired family resamples within category with a
Bonferroni correction over 40 longer effects and 40 changes. They
condition on the available fits. The extreme percentiles are approximate.
A secondary 200,000-draw unstratified check identified the same four gains
and one loss. Timing remains descriptive. No release or confirmation
prompts entered the screen.

## Artifact disposition

Philip retains every attempt, model, response, pin and receipt under
`artifacts/foundation-1228/` through the 1.3 decision. In `morning/`,
keep `long/`, `long-coverage/amendment.md`, `long-coverage/extended-checked.sha256`
and `cutoff/`. From the checkout root use the project Python to run
`morning/cutoff/audit.py full`, `length_parts.py greedy` and `sensitivity.py`
under that artifact tree. The latter two are secondary diagnostics.
Use revision `ca8a46b2` for the original code identity.
