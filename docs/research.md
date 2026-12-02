# Research context

The objective is faster complete requests with the target's verification semantics
preserved. The released W1_M drafter is faster than the released DFlash Q4_K_M drafter
(Baseline) in every scenario of the frozen public gate
([release result](../results/release-retrain/result.md)); Baseline stays the fixed reference
for new work. Csmallbroad is a retained compact fallback, not a promoted winner. Current model
and execution behavior live in [model](model.md) and [execution](execution.md).

## What prior work tells us

| Question | Relevant knowledge |
| --- | --- |
| Why W1_M and a compact fallback? | [Retained precision, latency and memory tradeoffs](../results/retained-drafter-tradeoffs/result.md) |
| Where does W1_M stand now? | [Release drafter on the frozen public gate](../results/release-retrain/result.md); earlier: [final 220,095-update HE4broad state](../results/he4broad-final-standing/result.md) |
| Did longer training help? | [Fixed-data W1_M failure](../results/he4-fixed-data-continuation/result.md), [forty-sequence HE4broad run](../results/he4broad-fresh-source-training/result.md), [final 15,647-capture state](../results/he4broad-final-standing/result.md), [inconclusive Csmallbroad continuation](../results/csmallbroad-continuation/result.md) |
| Which activation choice has evidence? | [Activation family comparison](../results/activation-family-comparison/result.md), [fixed clipping control](../results/fixed-versus-learned-clipping/result.md) |
| Can lower kernel cost compensate for quality? | [Binary execution screen](../results/binary-method-comparison/result.md), [complete execution costs](../results/execution-speed-and-model-quality/result.md) |
| What did earlier models establish? | [Turing quantization](../results/turing-quantization/result.md), [released block drafters](../results/released-block-drafters/result.md), [equal-budget A8 recovery](../results/a8-equal-budget-recovery/result.md) |
| Which correctness lessons survive? | [Verifier controls](../results/verifier-and-runtime-controls/result.md), [CPU gradient/export contracts](../results/cpu-training-contracts/result.md), [cache and arithmetic parity](../results/native-parity-diagnostics/result.md) |
| What remains a hypothesis? | [Research idea map](../results/research-hypotheses/result.md), [data and objective controls](../results/data-and-objective-controls/result.md) |

The complete entrance is [FINDINGS](../FINDINGS.md). Results preserve model/target eras,
data roles, budgets, failed attempts and limitations. Historical Qwen3 F16 EAGLE/DSpark
rates cannot be put on the same leaderboard as modern Qwen3.5 W1_M rates. Development
repetitions reduce timing noise without creating independent quality examples.

## Using the evidence

Useful reports are local under `results/sources/`; the independent archive under `artifacts/archive/`
preserves their supporting history and implementation. See [evidence access](evidence.md).
Old runbooks and proposal records are not current instructions or authorizations.
Some states were deliberately retired; a readable finding does not guarantee that its
experiment can be resumed. The current [support boundary](support.md) describes what this
repository actually implements and qualifies.
