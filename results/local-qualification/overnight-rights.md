# Screening bank overlap and source review

2026-12-28. Keep the [proposed screening bank](dataset-review.md) and
[428-case evaluation](suite13-candidate.md) quarantined. No rows were
deleted or admitted. This is a risk screen. No release clearance was issued.

## What changed

The [v2 audit](overnight-isolation.md) establishes the provenance of 24 public
long inputs. It leaves 7,634 finding groups covering 111,485 candidate
pairs. Identity checks and comparisons of matching spans cannot establish
semantic independence by themselves.

Neon classified the retrieved matches after removing common scaffolding.
The parent independently checked all eight links below in the pinned report,
verified the source hashes and recomputed sequence similarity on lowercased
word tokens using SequenceMatcher with autojunk disabled. Ordinals are
one-based in the original v2 plan. Similarities indicate risk, not proof.

| Fit view | Other input | Similarity | Concern |
| --- | --- | ---: | --- |
| 429 | DEV 1005 | 0.926 | Highly similar instruction |
| 639 | DEV 1063 | 0.870 | Short prompt |
| 91 | DEV 1045 | 0.818 | Short prompt |
| 247 | DEV 728 | 0.712 | Math template with changed parameters |
| 911 | DEV 184 | 0.519 | Potentially equivalent coding task |
| 808 | DEV 713 and protected 1321, 4453 | 0.510 and 0.435, 0.435 | Math template, including frozen gate text |

Stage matched alternatives for these six families. Inspect 350, 746, 671,
739, 637 and 779 for template overlap, and 605, 614, 205, 619, 647 and 843
for embedded passages. None of these findings proves contamination of a
current public score. The three hard historical suite DEV findings remain.

The 30 extra agentic cases produced 19,890 SWE pairs plus six cross-source
matches. Shared wrappers, issue templates, markup and environment logs
appear to explain the flags. No direct repository link was detected.
The three flagged long additions had 28 prior-only matches consistent
with common formatting, header or URL text. Keep human adjudication open.

None of the 32 new follow-ups matched at the pending stage. Three shared a
hashed network identifier with training records, which does not establish
author identity. Eleven may depend on the original reply. Check coherence
and repeat isolation after generating the missing NVFP4 histories. Include
answers in the audit because past generated replies triggered shared spans.

## Before generation or release

- The 968 control, 114 alternate and 32 calibration views predate both new
  exclusion ledgers. The parent reproduced gaps of 3,649 original-suite and
  4,234 expanded-suite names in each protection file. Rebuild from the union
  of ledgers, keep alias guards and repeat full isolation on new inputs.
- The 56 proposed human follow-ups passed the recorded OASST2 provenance
  and review filters across 168 nodes. Eighteen are outside English, eight
  nodes had a single PII vote, and ten replies carry some failed-task votes.
  Check language balance and review these examples before claiming quality.
- Verify redistribution rights and attribution for each repository, full-text
  paper, benchmark and derived example. Check source terms and model notices
  for Nemotron and the tool corpora, WildChat withdrawal updates, and the
  exact NVFP4 checkpoint. Keep upstream benchmark text private. An automated
  contact/secret scan cannot rule out personal information. Repeat privacy
  review on final data, generated responses and public logs.
- Protect fixed membership. No benchmark replacement or waiver based on
  observed outcomes. Missing historical records limit retrospective claims.

## Artifact disposition

Private inputs and aggregate checks remain under
`artifacts/overnight-1228/{isolation,rights,lead}/`. Verify the rights
directory against `SHA256SUMS`. Retain the scripts, audit reports,
`substantive_review.json`, `sources_and_safeguards.json` and the independent
`lead/checkrisk.py`. No protected outcomes or network identifiers are in
this record. Review and preserve the old bank before any replacement.
