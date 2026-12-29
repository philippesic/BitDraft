# Can the 5080 host hold a production bank?

2026-12-29. At 100,000 captures with lengths like these, fused features
alone would exceed the entire 916 GiB root filesystem. Before full QAT,
size a durable store and test the loader on a bank larger than host cache.

## Storage and I/O

Each fused token including the prompt uses 2,560 FP16 values. The eight
raw layers need eight times that space. Scaling the 967 usable records
in each paired screen to 100,000 gives the following estimates. They
exclude metadata, model, checkpoints, free space reserve and backups.

| Thinking prompts | Fused GiB | Raw TiB | Application reads per matched pass in TiB |
| --- | ---: | ---: | ---: |
| 7% | 976 | 7.62 | 3.43 |
| 30% | 1,068 | 8.34 | 3.96 |
| 60% | 1,182 | 9.23 | 4.41 |

The original control also had one response too short for training.
Its 968 records totaled 1,978,861 tokens, 9.44 GiB of fused tensors
and 10.22 GiB in the fused directory. The whole directory scales to
about 1,056 GiB. The window caps leave stored feature sizes unchanged.

The loader reads a full feature file per cache miss. With a one-entry
cache and next-group prefetch, records repeated immediately 9, 15 and
8 times across 4,036 updates in the respective mixes. These are counts
from the actual matched schedules. Two CPU replays of segments chosen
to exercise reuse verified 64 opens over 66 visits, including the final
prefetched visits. The table excludes end-of-pass look-ahead and retries.
Operating system caching and staging can reduce physical I/O.

## Local time at unchanged rates

For 968 control rows the width-eight writer took 992.071 seconds,
replay and fusion took 19.526 seconds for the pilot plus 2,106.278
for the rest, and a separate audit took 152.096. At 100,000 rows
this projects to 28.5, 61.0 and 4.4 hours respectively before training.
That extrapolation includes the pilot's process setup and eight-record
shards. It covers only the 7% control profile. Different output lengths,
sharding and hardware require their own timings.

Verify space for the complete fused dataset or qualify a staged loader
that preserves update order. Verify retrieval before considering any
change in raw feature retention. No transfers or removals occurred.

## Where to measure first

Start with the lifetime of the replay and fusion processes. The 120
nonpilot control shards each loaded the target onto the GPU again.
The launcher also started a fresh fusion subprocess for each shard.
In 119 intervals from a saved replay spec to the next, 34% of time
preceded the raw result, 46% was between raw and fused results and
20% followed fusion. These are file timestamps across stages that
include setup, checking and I/O. Over 118 comparable intervals their
elapsed time agreed with logged progress within 0.07 seconds.

The 30 shortest shards averaged 8,260 tokens and 14.79 seconds. The
30 longest averaged 25,214 and 18.45 seconds. Longer work per launch
or reuse across verified shards warrants a controlled test. Preserve
per-shard clearance, hashes, recovery and exact teacher behavior. No
speedup has been measured from making such a change.

## Artifact disposition

Audited on revision `15f1b80d` using the completed writer and replay
receipts under `artifacts/foundation-1228/`. The audit checked hashed
metadata and payload sizes for every referenced feature, with full
reads on the CPU witness subset. Philip retains the inputs through
the 1.3 storage decision. Use the project Python with the repository
on the import path and CUDA hidden. In `morning/capacity/` run
`check.py`, `witness.py` and `phases.py`. Verify `evidence.sha256`
and `phases.sha256`. The phase estimates require original file timestamps.
