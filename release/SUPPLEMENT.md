# BitDraft W1_M supplementary benchmarks

The [release benchmark](../README.md#results) measures general use across 1,922 prompts.
These smaller tests ask when a specialized drafter helps and whether a different
one-bit training method improves acceptance. They use experimental builds and the
same Qwen3.5-4B Q4_K_M target. The published weights and runtime are unchanged.

## When does specialization help?

Repository-specific training gave the largest gain. On 64 code prompts from
60 llama.cpp files excluded from pack training, the one-bit pack decoded **9.1%
faster than the equally trained 4-bit drafter** (95% interval 7.1–11.2%).
Including prompt processing and local HTTP, throughput rose from 241 to 256 tokens/s.

| Workload | General 4-bit | General W1_M | Specialized 4-bit | Specialized W1_M |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp code | 320 | 341 | 339 | **370** |
| Coding assistant turns | 448 | 469 | 447 | **483** |
| Document questions and summaries | 323 | **328** | 323 | 320 |

Values are decode tokens/s on an RTX 5080, one greedy request at a time, draft
depth three. All configurations reproduced the target’s tokens. The code packs
used a 16,384-token shortlist. With that same shortlist alone, general W1_M
reached 348 tokens/s, so most of the gain came from training.

The other rows use the original 65,536-token shortlist after a smaller list
hurt document throughput. Each covers only 16 prompts. The coding assistant
test replayed turns from seven sessions and measured a 1% end-to-end gain over
general W1_M. It did not measure coding success. On both workloads, rank-eight
LoRA adapters trained faster but their extra matrix operations slowed decoding.

## Does Hadamard rotation improve acceptance?

After 4,000 updates, rotation trailed ordinary one-bit training in both trials.
Each cell gives the share of proposed tokens accepted by the target, averaged
over two training seeds on 36 prompts.

| Starting weights | 4-bit control | Ordinary one-bit | One-bit with rotation |
| --- | ---: | ---: | ---: |
| Original BF16 | 61.7% | 49.9% | 46.1% |
| Trained release pair | 59.8% | 57.3% | 54.2% |

Starting from BF16, the rotated drafter improved from 31.2% at 500 updates
to 46.1% at 4,000. A linear forecast from its first two checkpoints missed
the measured endpoint by 11 percentage points. These short runs cannot
reliably predict acceptance after a full 825,000-update training run.

[Methods and uncertainty](../results/5080-research/result.md) ·
[Per-request measurements](../results/5080-research/requests.csv) ·
[CPU and Metal comparisons](../results/serving-followup/result.md) ·
[Exact consistency-mode fixes and tree screen](../results/verification-and-trees/result.md) ·
[Weight-Space Programming compression study](../results/weight-space-programming/result.md)
