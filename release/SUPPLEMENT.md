# BitDraft W1_M supplementary benchmarks

These experiments used the original W1_M before the WSP update. They measure whether
training a drafter for a specific workload improves performance on that workload.

## When does specialization help?

| Workload | Prompts | Decode vs specialized 4-bit | Full request vs specialized 4-bit |
| --- | ---: | ---: | ---: |
| llama.cpp code | 64 | **1.091×** | **1.064×** |
| Coding assistant turns | 16 | **1.082×** | **1.029×** |
| Documents | 16 | 0.990× | 0.993× |

The 95% intervals for decode are 1.071–1.112×, 1.055–1.123× and 0.950–1.024× respectively.
The document comparison is consistent with a tie. Both drafters got the same domain training
and token list per workload. Full requests include prompt processing and local HTTP.

The code prompts came from 60 llama.cpp files excluded from training. The assistant
prompts came from seven sessions. All configurations reproduced the target’s greedy tokens
on the RTX 5080 at depth three. These tests measure speed only.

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
[Per-request measurements](../results/5080-research/requests.csv)
