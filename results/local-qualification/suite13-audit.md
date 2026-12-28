# NVFP4 workload and concurrency audit

December 27, 2026. **Historical diagnostics only.** The [isolation
audit](isolation.md) quarantines DEV, public and reference pending review.
None of these comparisons has a clearance receipt. No task was dropped or
replaced. Keep all results out of model selection and release claims.

The [pinned roster](../../bitdraft/eval/suite13-roster.json)
has 342 public prompts, 32 concurrent prompts, 632 separate reference
prompts and 52 DEV sources for the [cap study](suite13-caps.md).
All 1,058 have distinct IDs, stored group keys and rendered token digests
within this roster. A second
preparation from the saved 52 target histories and sampler receipt reproduced
the task file byte for byte. No reference model scores entered selection.

## Coverage before measurement

| Workload | Count | Input tokens min / median / max | Task coverage and limits |
| --- | ---: | ---: | --- |
| General | 110 | 21 / 156.5 / 2,943 | 11 balanced categories, 15 source families, 45 subject or fallback labels |
| Sampled | 66 | 21 / 152.5 / 1,866 | Six distinct per category, two each for 9201–9203, 34 labels |
| Thinking | 24 | 25 / 84 / 722 | Six per category, 13 labels, shorter than the other SPEED panels |
| Follow-up | 16 | 310 / 875 / 1,114 | Four writing/humanities, three each coding, extraction, reasoning and science/math |
| Long | 24 | 8,215 / 12,685 / 18,775 | Four per nominal length × entropy, seven subcategories |
| Agentic | 30 | 6,896 / 15,983 / 24,179 | One OpenHands history per repository, one turn, no task execution |
| Tools | 72 | 330 / 493.5 / 1,830 | Six BFCL strata, one to six native functions per request |
| Concurrency | 32 | 23 / 167.5 / 1,089 | Two coding, three per other general category |

General includes 29 HLE and 23 Spec-Bench sources. All ten summaries
come from CNN/DailyMail and all ten QA prompts from Spec-Bench. Coding
includes four Go, three JavaScript and one Python HumanEvalPack item plus
two CodeContests items. STEM includes three each physics and computer
science plus medicine, materials science, wireless communication and ecology.
The ten multilingual prompts cover five math requests (Spanish twice,
Korean, Thai and Portuguese), four translation pairs (German–English,
Arabic–Russian, Russian–Chinese and Arabic–English) and Italian
summarization. This panel has little within-language replication.
The RAG slice includes eight retrieval questions and two table/text
extractions. Format labels use literal structured-output and code markers
and can miss implicit formats. The private report includes counts per
category. Do not treat the labels as semantic grading.

Reviewed first and second user turns together. The retained second turns
change constraints, request transformations, add evidence or refer to an
earlier answer. Excluded unrelated second questions such as standalone
word problems. The target generated the intervening answer once. Five
of 16 public histories and five of 32 reference histories reached 1,024
tokens. No regeneration or substitution based on answer content.
The tool filter checks question shape, unique names per request, parameter
trees and required keys, function and schema identities, and native rendering.
Some names recur with different schemas, including weather requests.
Only 64/72 target replies had complete call markers with offered names
and required parameter names. Six capped replies were prose, one hit the
cap inside a call and one had a duplicated closing parameter tag at EOS.
The count checks structure only. Argument values, tool execution and
task success remain unverified. All arms retained these cases.

At 8K all four high-entropy prompts continue books. At 16K two continue
books and two use creative writing. All four 16K mixed prompts are
needle retrieval. The 8K mixed set adds math and biology/medicine.
Low entropy consists of three code completions and five sorting requests.
Input compression (zlib bytes / raw bytes) has 10th–90th percentiles
0.186–0.417 on long and 0.194–0.337 on agentic. For short general
questions the same measure spans 0.415–1.099 due partly to framing overhead.
These input descriptors do not measure generated-token predictability.

## Exposure

The new reference is disjoint by stored group key within this protocol.
That check was insufficient to establish separation from historical
training. DEV selection drew from existing development banks. The initial
identity check protected the public and reference tasks against those banks
but did not check DEV itself against all earlier streams. The later reverse
audit found one WildChat prompt with the same token hash as a historical
Nemotron TRAIN generation, and one DEV repository in two TRAIN records used
for WSP ranking. This does not establish optimizer exposure.

The wider audit flagged 14/52 DEV, 34/342 public, 67/632 reference and
0/32 concurrency inputs. The two hard links were both on DEV. All 30
public agentic prompts had lexical hits on current proposals. Shared
scaffolding can trigger matches. Offline review is still required.
Earlier public Q4_K_M measurements used the parent qualitative split,
agent histories and portions of the specialist sources. These are fresh
NVFP4 measurements of published controls on previously exposed sources.
The separate 632 use 16 general, 10 thinking and 12 sampled rows per
category and twice each other public quota. The 80 coding rows include
nine follow-ups and near matches. Larger independent quotas exhausted
the eligible coding pool before batch selection. The smaller balanced
reference was fixed before scoring.

The local audit checks 3,181 bank rows including repeated views, retained
2,638 writer identities, the 987-ID WSP frequency roster and both probe
subsets. It checks opaque protected aliases, repository keys and native
token hashes. The narrower check found no exact match between the generated 7,118
exclusions and 1,114 reviewed TRAIN, calibration and swap views. The
wider audit above supersedes it for any admission decision. See [known historical gaps](split-audit.md) and
[earlier text checks](dataset-review.md). Shared OpenHands boilerplate
is excluded from text matching. Repository identity cannot detect unknown
forks. Tool task IDs, names, schemas and prompt text are distinct checks.
No heldout responses were read. The separate 1.3 exclusions and gate
texts must accompany the existing protection inputs in future curation.

## B1 and concurrency

All 512 requests passed on the [fixed local build](stock-sampling.md).
Target-only and the three drafters matched B1 target tokens, content
and stops. Across B1/2/4/8 the 32 cases generated 6,267 tokens per arm.
All 288 concurrent draft responses reproduced their own B1 counts.
Stock accepted 3,711/7,543 at every width, W1_M 3,649/7,729 and WSP
3,579/7,935. Mapped libraries, draft-only kernel markers, HTTP overlap
and independent native counter checks passed. No unpatched timing enters.

| Arm | B1 | B2 | B4 | B8 |
| --- | ---: | ---: | ---: | ---: |
| Target | 225.6 (1043/1160) | 343.6 (1142/1287) | 433.6 (1544/1974) | 494.2 (2936/3332) |
| Stock | 322.2 (588/942) | 372.9 (884/1358) | 389.0 (1621/2154) | 393.9 (3189/3915) |
| W1_M | 355.6 (553/898) | 414.9 (817/1289) | 430.7 (1486/1961) | 432.0 (3026/3657) |
| WSP | 345.8 (562/914) | 403.9 (854/1326) | 417.6 (1543/2055) | 423.0 (3047/3794) |

Aggregate tokens/s divide emitted tokens by summed wave spans. Parentheses
give median/p95 request milliseconds. W1_M/target paired wave intervals
are 1.468–1.686×, 1.096–1.335×, 0.900–1.106× and 0.850–0.892×.
W1_M led at B1 and B2. B4 is unresolved. Target led at B8 with just
four waves. One synchronized pass per width cannot characterize changing
arrivals, saturation or serving queues.

## Artifact disposition

Philip owns `artifacts/suite13/` through the 1.3 decision. Keep inputs,
raw sessions, sealed histories, negative controls and reports for replay.
Jobwatch tasks 922–924 and 926 cover sampler, histories, pilot and batch.
The NVIDIA evaluation prompts and outputs stay private. Use the
[reproduction steps](../../docs/evaluation.md#running).
