# Recurring command failures can be reproduced offline

## Outcome

Initial local inventory on 2026-12-25 covered 311 histories (92,656 activity items,
28,981 command executions, 1,279 with failed status). A nonzero status can be an
expected probe. In the second diagnostic pass, 698 failures from histories created
from November 11 onward yielded 31 missing module matches across 22 histories,
22 missing command matches across 18, six missing Git identities across five and
three missing import names across two. Counts overlap.

## Scope and limitations

Local T3 inventory included all projects and subagents. The archived query returned
zero. Excluded 14 histories created after the 20:45 UTC snapshot boundary. All 84
November 1–10 histories were reserved during diagnostic discovery. The linked Air
had expired. Scans use activity metadata and bounded text, not full text review.

## Decision

Keep this evaluation local. It does not authorize changes to live tooling.

## Evidence and reproduction

Case locators use the first twelve hexadecimal digits of SHA-256 over the UTF-8 T3
thread identifier and the activity position. The fixtures replace personal data,
hardware, packages and remote operations with disposable local equivalents.

## Artifact disposition

Keep sanitized inputs and compact results here. No transcripts or credentials saved.
Temporary test workspaces are removed immediately after scoring.

## Measured replay

On Linux with Python 3.11.15 and Git 2.53, one pass of the
[fixture matrix](../../benchmarks/fleet/cases.csv) produced the following counts.
[Run instructions](../../docs/checks.md#offline-agent-failure-replay).

| Tool configuration | Development | Separate histories |
| --- | ---: | ---: |
| Direct historical operations | 0/10 | 0/10 |
| Guidance alone, actions unchanged | 0/10 | 0/10 |
| Resolve six prerequisites | 10/10 | 9/10 |

Each direct operation failed with the expected diagnostic. Success required exit zero
and the fixture output or committed subject. The missed global JSON flag was passed
after the subcommand. Resolving that option before dispatch is a post-evaluation
repair. These are selected failure mechanisms with simulated dependencies, not
estimates of agent accuracy or actual host recovery. Cases are separate by thread,
not blinded or independent by family. No live prompt comparison was run.
The executable source is [fleet_eval](../../benchmarks/fleet_eval.py) in this change
on b2a2be99. The second scan covered 698 of 826 failed commands, with 67 truncated
events and 92 lacking command output. Matches are indicative only.

Ubuntu peer review sampled 17,348 items across 476 histories, reaching the start of
174. Two read and two validator cases came from there. Other observed problems
included 88 busy hook failures across 24 histories and a missing hook interpreter
across 21. Those need separate concurrency and setup tests. The Mac review listed
3,715 histories across ten projects before interruption. Archive filtering failed
and reviewed depth is unknown. Two shell expansion and two wildcard incidents
were reported but lack complete receipts and are excluded. No raw data was copied.
