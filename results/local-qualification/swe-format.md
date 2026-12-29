# Why did chat-start tokens appear in generated tool calls?

2026-12-29. Check the requested tool format before scaling the agentic
bank. All 11 answers containing unexpected chat-start tokens came from
SWE-Rebench openings requesting wrapped JSON. Re-rendering all 239 SWE
views reproduced the saved prompts token for token. The special IDs
were present in the model outputs and survived replay.

## What the matched conversations show

For 58 training pairs, issue-only keeps the same system message, user
issue, convention, thinking setting and sampler. Removing later turns
also removes past examples of the requested tool syntax.

| Format | With history | Issue only |
| --- | ---: | ---: |
| Native | 42/42 | 42/42 |
| Wrapped JSON | 8/9 | 0/9 |
| Fenced Markdown | 7/7 | 0/7 |

The counts measure whether the raw response contained a call in the
requested syntax, with a known name and the required argument keys.
We did not execute calls or grade whether a call was needed. Many
Markdown openings elicited shell code. The native format includes tool
definitions through the model template. The alternatives embed them
in a text instruction. Removing history changes both task state and
format examples, so a difference in drafting performance between these
arms cannot establish the value of history alone.

Across all 239 views, including calibration and overlapping alternatives,
177 passed the raw shape check. Only 168 passed when thinking responses
had to place the call after a reasoning close. Nine histories stopped
naturally with a parseable call and no reasoning close. This sensitivity
check leaves the serving parser's treatment of these cases unresolved.

## Training exposure

Across the six overlapping training pools, 29 of 30 chat-start tokens
were also greedy teacher targets. In one sampled view the teacher
predicted a tool opener instead. Of 1,342,622 eligible three-label
windows, 87 scored a chat-start token and another 2,180 had one earlier
in context. Counting all spans that reached the first marker would
overcount one window on the sampled view.

The two core controls selected 17,814 agentic windows. Of these, 54
scored a marker and 1,000 more contained one in prior context. A broader
check found 9,802 windows from answers missing the requested call shape,
including 6,361 from Markdown openings. The issue-only alternative
selected 11,021 such windows. These counts describe whole responses.
They cannot tell us how many individual predictions hurt drafting.
The drafter learns the target's actual behavior, including its mistakes.
Preserve the original answers and compare matched formats before
changing the data mix or excluding supervision.

## Artifact disposition

Philip retains the seven banks, writer streams, teacher replay and
fit plans through the 1.3 data decision. No filtering or regeneration.
Under `artifacts/foundation-1228/morning/`, run `data-audit/verify.py`
for the 92 plans and `data-audit/parser/check.py` with the project Python
for vocabulary, rendering and parser controls. The parser checks use
the NVFP4 GGUF vocabulary, native tokenizer and the frozen bank inputs.
Use `verify_exposure.py` with the project on the Python path to compare
the first 12 completed fits with the maintained supervision functions.
The independent checks are pinned in `exposure-first12.sha256` and
`parser-reviewed.sha256`. No raw message content is in this report.
