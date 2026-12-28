# Trained control feasibility

2026-12-28. Shortlist Q1_0 for the inexpensive independent one-bit fit.
Keep IQ1_S open if the training implementation can afford codebook updates.
Treat the higher-precision export and actual training recipe as separate
choices. The probes establish feasibility only.

## Training probes

Neon used 1,966,080 parameters from the first BF16 gate, up and down
matrices, 1/216 of the full FFN stack. The inputs, projection head and
supervision were synthetic. A single CPU benchmark trained 60 steps
with 32 examples per step unless indicated. No TRAIN or evaluation data.

| FFN | Initial → final validation cross entropy | Mean ms/step |
| --- | --- | ---: |
| W1_M A4/A8 | 4.6503 → 4.5119 | 11.17 |
| Q1_0 derived scale | 5.5458 → 4.7164 | 6.98 |
| Q1_0 learned scale | 5.5458 → 4.9945 | 7.90 |
| IQ1_S code search each step, 20 steps | 4.2893 → 4.2320 | 1,978.35 |
| IQ1_S code search every sixth step | 4.2893 → 4.1273 | 334.37 |

IQ1_S starts from a different assignment than native uniform-importance
PTQ (5.8978). Direct packing reproduced final IQ1_S loss, whereas a fresh
native quantization degraded it to 5.9130. Q1_0 learned-scale direct packing
also preserved the final loss. The CPU search overhead includes an exhaustive
prototype. It cannot price an optimized GPU trainer or establish a ranking.

The parent repeated the 60-step probe with two training seeds (2026 and
2027) on the same synthetic task and validation set. Q1_0 derived scale
at 0.0004 achieved 4.7164 and 4.7551, better on both seeds than 0.0001
and 0.0008. Dense and NVFP4 both regressed at 0.0002 (dense 0.4730 to
0.8551/0.9132, NVFP4 0.8017 to 1.2245/1.0943). At 0.00001, dense held
near 0.47 and NVFP4 near 0.80. Neither result sets a production rate.
Run separate rate pilots with matched data, budget and a deployable export.

## Native formats

The original trained Q4_K_M control (SHA-256 prefix `acfb6351`) supplied
the weights because its FP32 masters were retired. The five new files are
re-quantizations for testing, unsuitable as new trained release controls.
Export future high-precision variants directly from the new dense master.

| File | MiB | FFN |
| --- | ---: | --- |
| NVFP4 FFN only | 352.18 | NVFP4 |
| NVFP4 all, plain | 350.89 | NVFP4 |
| NVFP4 all, tensor scales | 350.90 | NVFP4 |
| Q1_0 FFN only | 181.32 | Q1_0 |
| IQ1_S FFN only | 203.47 | IQ1_S |

The import checks loaded all six files including the original, verified
43 quantized tensors each and exercised first-layer CPU dot products.
The standalone context check failed on all six. Reproducing it showed
DFlash requires a paired target context. The 43 extra tensor scales
remove underflow in this export but add operations. Include both NVFP4
choices in native checks.

## Paired target contexts

Job 936 paired each file with Qwen3.5-4B NVFP4 on the 5080. All
112 outputs across seven configurations (including target alone), eight
exposed prompts, cap 128, and two opposite orders matched the target.
Each draft used depth three and the same external 65,536-token shortlist.
Native logs confirmed active shortlist selection and draft counts.
Proposal and acceptance counts repeated. Runtime was the December 27
fixed sampler with consistency 32 and no prompt cache.

| Drafter | Accepted / proposed | Full-request tok/s |
| --- | ---: | ---: |
| None | — | 223.1 |
| Dense control Q4_K_M | 50.80% | 340.4 |
| NVFP4 FFN only | 50.08% | 339.3 |
| NVFP4 all, plain | 49.88% | 338.4 |
| NVFP4 all, tensor scales | 49.88% | 336.2 |
| Q1_0 FFN only | 16.91% | 218.6 |
| IQ1_S FFN only | 43.74% | 312.4 |

NVFP4 is deployable under these conditions. Small timing differences
need more data. The Q1_0 conversion even trailed target alone. Fitting
is essential to evaluate it. A Q1_0-only comparison could miss a stronger
competitor, so price a direct-packed IQ1_S arm before deciding.

## Artifact disposition

Keep private prototypes, SHA256SUMS (`8402d372…`), export metadata,
native bridge and probe outputs under `artifacts/overnight-1228/controls/`.
The parent stored `checklr.py`, `checklr.json`, `ctx.json`, `ctx.log`,
`ctrlcheck.py` and `controls-pilot/` in the sibling `lead/` directory. No production QAT,
publication, upload or model replacement.
