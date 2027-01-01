# Glimmer development supervision

2027-01-01 Pacific. Use the ordered v2 audits under
`artifacts/glimmer/night/supervision-v2/` for new architecture work.
The [earlier screen](glimmer-architecture.md) and its original scores
used v1. Its quarantine mixed two decisions, whether an answer was
complete and whether the observed continuation could teach the drafter.

## Admission

The original 3,000 row seals were identical on replay. All 318 original
answer exclusions remain. Of 231 missing finals, 229 had one nonempty,
well-formed reasoning segment stopped at the output cap with no other
blocking issue. Two were repetitive. V2 admits those 229 for draft
supervision only, bringing the original usable depth-three windows from
1,374,560 to 1,734,833. Each trace supplies at most `n - 3` starts.
The last three positions never receive fabricated future labels.

The other 89 original slots needed replacements. Keep sampling, reasoning
mode, domain and output cap fixed per slot. Prefer the same source, subtype,
turn history and input length. After two failures relax source and subtype.
The first five new captures all failed answer checks. Three requested XML
or YAML, one JSON completion hit its cap and one prompt supplied tool
definitions only in text. Later picks require explicit tool declarations
and JSON for general structured output. This narrows format coverage.
It excludes 1,184 tool and 347 structured candidates from replacement
selection alone. Retain their original records.

The final three gaps were structured, greedy, thinking prompts. Across
five consecutive attempts per slot the teacher emitted protected text
in all 15 traces. Kept all blocked. Resumed from the sealed plans and
prioritized general JSON tasks over extraction after five failures.

Only 18 replacements changed source. The four structured, greedy,
thinking examples now come from four distinct families, all in
Nemotron IF Chat. This restores group coverage with limited diversity.

## Verified selection

All 3,165 captures passed provenance, alignment and feature integrity.
Of 165 new captures, 89 filled slots. The 76 rejected attempts included
37 JSON failures, 22 protected matches and 14 malformed routes. Reasons
can overlap. All 89 original exclusions and all 76 retries stay blocked.
The 3K selection has 2,768 automatically accepted and 232 draft-only
rows, including three new draft-only traces. The maximum reported tap
relative L2 error is 0.704%. Keep flags for 93 open fences, 25 possible
refusals and two tool format warnings. 1,089 traces hit the cap.

The 1K and 3K draws passed the existing prompt distribution checks.
The 3K has 4,787,911 input and 1,779,853 generated tokens, with 2,250
greedy and 750 sampled rows. All 36 domain, sampling and thinking groups
have usable windows. There are 1,770,853 starts and 5,312,559 labels.
Thinking contributes 45.37% of starts against 45.48% of planned caps.
Agentic tasks contribute 8.94% against 13.64%, conversation 14.92%
against 11.09% and documents 10.82% against 7.39%. The original prompt
mix alone cannot guarantee the same effective distribution after masking.

The CPU probe ran one epoch on the first 128 selected slots using
`latest`, seed 13, eight windows, width 64, 16 channels and batch 32.
All 88 greedy input digests matched in order, including six recovered
traces and two replacements. Initially one sampled tool prompt changed
fold as more aliases entered larger screens. V2 now resolves families
across 100K TRAIN before slicing. The rerun used 568 fit and 136 diagnostic
windows. This checks the reader and fit path only. The 128, 256, 1K and
3K orders, seals, family assignments and draft-only flags agree on their
shared rows. The 3K spans 2,829 of 94,259 TRAIN families. The greedy
probe sees 1,831 fit prompts and 419 internal diagnostic prompts.

## Pool coverage

The [prompt manifest](glimmer-bank.md) remains unchanged. All 500,000
IDs matched the frozen review ledger and source digest. Prompt review
excluded 96,243. Another 303,693 were outside the qualified draw.
The draw contains 100,000 TRAIN prompts and 64 reserved for calibration.
`artifacts/glimmer/bank-v2/supervision-v2.json` has one status per
candidate at `bank_ordinal - 1`. Pending prompts have no answer verdict.
Of the 100K TRAIN prompts, 96,835 still await generation.
Automatic checks do not certify semantic correctness or historical isolation.

SHA-256 pins for the private artifacts

| File | SHA-256 |
| --- | --- |
| `refill/indices.json` | `fbb91de5103a91e7535477dd8c3c33c3285a82da800612b8c82f95033ffe5a88` |
| `audit-3000.json` | `e545331deed4b46a11c42d7655de397efef874cde325fb32a481dc3bb67ba0d0` |
| `all.json` | `128a40af5a5f4272555e9ab9fb79dcfae01bfd10c13a4d7547b07895e23eaad2` |
| `bank-v2/supervision-v2.json` | `2bb70ed9e960abffc4f12a72326beae3f3a2935458e0da033596d43ca31f94bd` |

## Reproduction

Start from the original 3K, the same Unsloth NVFP4 target, `capture-v2`,
Q4_0 KV and prompt-scaled INT8 taps. Use the [local setup](../../docs/glimmer.md#running-an-architecture-screen)
and watched jobs. Changes to 8c5c020a in this commit implement v2.

1. Audit the original prefix with `tools.glimmer_answers`. Require
   complete feature checks and zero invalid captures. Quarantine causes
   a nonzero exit even when every capture is intact.
2. Run `tools.glimmer_refill ROOT BINARY PREFIX OUT` with `--pilot`
   for a five-row trial and without it to finish. Keep the saved plans
   for exact replay. The first pilot predates the format preference.
   Plans bind the byte digest of their parent audit. Original and retry
   directories use physical indices into the 100K draw.
3. Reaudit `refill/all-indices.json` in capture order and
   `refill/indices.json` in development order with `--indices` and
   matching `--count`. Also audit the first 128, 256 and 1,000 selected
   slots. Never use a bare physical prefix as the repaired selection.
4. Run `tools.glimmer_supervision ROOT ALL_AUDIT DEV_AUDIT OUTPUT`
   to verify membership, reservations, seals and distribution. The
   `d3_mix` factors convert uniform sampling of all observed windows to
   planned 100K output-cap shares by domain, sampling and thinking mode.
   These are diagnostics. They do not apply to the greedy fixed-window
   architecture probe or establish the production answer distribution.

## Artifact disposition

BitDraft development owns the private `artifacts/glimmer/night/dev`
captures, `night/supervision-v2` reports and plans, original audits,
`night/capture-v2` and linked runtime, and the candidate, ledger and
qualification files under `artifacts/recovery/bank` and
`artifacts/glimmer/bank-v2`. Keep them with the pinned teacher for
replay, future fitting and checking rejected attempts until a replacement
bank is verified and retirement authorized. No existing captures retired.
