# Which training examples changed?

December 29, 2026. Read the thinking screen as a comparison of complete
recipes. Increasing the thinking share changed the training weight of
almost every family. The swap to issue-only prompts affected fewer than
1% of the control's selected windows, limiting what a small result can
say about the value of history.

## Paired training draws

The table sums the two draws. Each used one seed, so we cannot separate
draw and seed effects. Each core arm used 967 families and 409,331 windows with
three scored labels apiece. Human follow-up training used 968 families
and 406,741 windows. The [weighting test](weighting-audit.md) used 967
families and 108,270 windows on each side.

| Contrast | Changed prompts | Changed replies | Windows reallocated | Unchanged prefix and labels |
| --- | ---: | ---: | ---: | ---: |
| History vs issue only | 58 | 58 | 0% | 99.04% |
| Greedy vs mixed teacher | 0 | 240 | 0% | 78.04% |
| Thinking 30% vs 7% | 220 | 219 | 23.86% | 55.95% |
| Thinking 60% vs 7% | 510 | 509 | 29.20% | 27.02% |
| Thinking 60% vs 30% | 290 | 290 | 22.31% | 59.89% |
| Human follow-ups vs openings | 250 | 250 | 0% | 77.81% |
| Joint caps vs natural weighting | 0 | 0 | 24.89% | 23.56% |

Reallocation is half the sum of absolute within-family window count
changes divided by the fixed total. The final column requires the same
family, anchor index, full input prefix through that anchor and all three
labels. It measures overlap in the examples. Order, weights, batch
composition and the optimizer can still differ. We checked every
selected anchor against its source and the actual training budgets.

At 30%, 738 of 747 families with unchanged token streams received a
different number of windows. At 60% all 457 unchanged streams did.
Changing the sampler alone left window allotments intact. Of 259 switches
from sampling to greedy, 19 produced the same tokens. The mixed
control supplied 93,251 sampled windows versus zero in the greedy arm.
The history test changed only 3,933 windows and included a change in
[how tool calls were formatted](swe-format.md).

## Thinking exposure

| Thinking prompts | Selected windows from thinking | Windows from unclosed responses | Windows after reasoning closed | Distinct label positions |
| --- | ---: | ---: | ---: | ---: |
| 7.24% | 21.81% | 16.34% | 5,895 | 433,584 |
| 29.99% | 58.71% | 39.45% | 25,721 | 585,905 |
| 59.98% | 84.09% | 52.84% | 41,975 | 720,549 |

Distinct positions cover all responses in the arm. Overlapping windows
can train a position more than once. The share of scheduled learning
rate multipliers allocated to thinking records was 19.78%, 52.64%
and 78.87%, respectively. These are sums over update groups, before
gradient clipping and Adam. They cannot establish gradient contribution.

## Artifact disposition

Philip retains the local original streams, features and fits in
`artifacts/foundation-1228/runs/integrated-v4/` and
`artifacts/foundation-1228/lead/shortfall-check/mix-ready/` to reproduce
the paired screen through the 1.3 training decision. At `2bc97904`, use
the project Python with the checkout root on `PYTHONPATH` and CUDA
hidden. In `artifacts/foundation-1228/morning/`, rerun `changes.py`,
`loss_budget.py`, `sampled-share.py` and `data-audit/table.py`. Verify both
`changes.sha256` and `sampled-share.sha256` from the repository root.
