# NVFP4 target qualification

2026-12-27, RTX 5080. The pinned NVFP4 target passed single-slot
greedy serving and synthetic replay on [patched local v14](result.md#local-v14)
at `1bdbc810`. The [subsequent split audit](split-audit.md) quarantined
26 prompts. Keep these original bindings for reproducibility only. The Q4_K_M
writer remains unchanged. No fresh roster responses, fit, selection,
sampled qualification, heldout evaluation or speed claim.

## Model and vocabulary

Downloaded [FreedomAISVR's pinned GGUF](https://huggingface.co/FreedomAISVR/Qwen3.5-4B-MTP-NVFP4-GGUF/blob/40d7da0f7f9ad67fb21e4d6b699064fbcaf63a34/qwen35-4b-mtp-nvfp4.gguf)
to `artifacts/models/qwen35-4b-mtp-nvfp4.gguf`. Buffered and direct reads
before and after the checks matched 2,611,783,424 bytes and SHA-256
`5447bdb8596601fa20f41e849da0a15fca7da389d3ffdab6d0aeb64634064fa5`.
The qwen35 file has 256 NVFP4, 184 F32 and one Q6_K tensor. Native
capture reported 32 active layers of 33. All four servers ignored the 15
tensors of block 32, the single NextN layer. Only external DFlash
speculation was active on the three draft arms.

The tied 248,320 × 2,560 Q6_K embedding matches the Q4_K_M target
byte for byte (`9bb406bf`). Requantizing the NVFP4 file's table one row
at a time with the patched helper reproduced the full Q4_K trainer
head (`b8625205`, codes `1cc326b9`) and all 65,536 released shortlist
rows. Stock, release and derived WSP share the NVFP4 tokenizer metadata
apart from the draft mask ID 248077.

## Writer bindings

NVFP4 changes padding from 248055 to 248044, explicitly disables added
BOS and changes the chat template (`7f0e5290` → `a4aee8af`). The tool
argument loop and the default when thinking is unspecified differ.
Keep thinking explicit. Both native helpers produced identical text
and token IDs on all 1,000 TRAIN and 60 agentic DEV prompts from
[the independent roster](../binary-rehearsal/result.md#independent-screening-roster).
The NVFP4 HTTP template and tokenizer reproduced all 1,060 token hashes.
All five native EOG IDs (248044, 248046, 248063, 248064, 248065)
stopped immediately when forced individually. The writer removed each
terminal token. Automatic BOS and EOS insertion are off.

Under `artifacts/nvfp4-qualification-1227/`, `manifest.json` (`df01da64`)
binds the original manifest `e2092d19`, updated bank rows, both DEV
lengths, prompt hashes and 125 new eight-row shard bindings. The TRAIN
order and 103,726 protected identities are unchanged. `writer.json`
(`dbb3db52`) uses one slot, 18,432 context, batch 512, checkpoints
off, seed 9301 and order seed 9407. Keep the 60 DEV repositories
separate. The two lengths reuse the same groups. Recheck bindings if
the roster, exclusions or runtime change. Reserve calibration before fitting.

## Native checks

The maintained comparison used 10 synthetic prompts (19–6,628 input
tokens), one warmup per arm, depth three, one slot, 32,768 context,
normal checkpoints, F16 KV, flash attention, consistency 32 and zero
cache RAM. All 30 draft responses matched the target's token IDs, text
and stops. Each arm returned 519 tokens including five EOS tokens.
Five requests hit their cap. The target proposed zero drafts. Stock
(`83586a63`), release (`5d1f4e76`) and derived WSP (`991b1423`) proposed
513, 545 and 557. Writer settings reproduced all ten target signatures.

Separate Nsight Systems CUDA traces on two requests per arm showed
3,185 NVFP4 matrix kernels with Q4 activations in each of target-only
and WSP. Vector kernels also ran (6,194 and 2,722) with Q8_1 staging
in the decode path. Only the WSP trace had packed WSP attention
(276 launches) and fusion (9). These counts establish dispatch.
They do not establish all-FP4 decoding or a speed advantage.

On six synthetic prompts the native capture helper matched HTTP greedy
output, including the terminal decision. Replaying the same streams in
chunks of 32 matched all 346 argmax labels and all 145,510,400 FP16
values across eight taps byte for byte. The full writer and replay
pipeline on the new bank, sampled behavior and multi-slot serving
remain outside this check.

## Artifact disposition

Philip owns the pinned model and the ignored qualification directory.
Retain both, the runtime inventory `ae04c480` and the original roster
through the 1.3 decision. Run `sha256sum -c SHA256SUMS` in the directory
to verify the evidence (checksum list `658e4185`). It includes `head.json`,
`head.gguf`, `greedy/result.json` (`878d29b7`), raw HTTP receipts,
`dispatch-*/trace.sqlite`, `capture/summary.json`, `http/summary.json`
and reproduction scripts. GPU jobs 879, 881, 883 and 884 ran via
jobwatch. Use fresh output paths for any repeat. No old runs retired.
