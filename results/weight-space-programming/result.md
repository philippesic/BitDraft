# Weight-Space Programming compresses BitDraft W1_M by 41–51% offline and motivates native 24K–32K shortlist variants

Although `Qwen3.5-4B-BitDraft-W1_M.gguf` quantizes all feed-forward weights to 1 bit (`54 MB`),
the remaining Q4_K/Q6_K components—vocabulary shortlist (`94 MB`), attention (`90 MB`), and
target-feature fusion `fc` (`30 MB`)—leave the full file at `279.4 MB` (versus `381 MB` for
released DFlash `Q4_K_M`). This investigation tested whether mechanistic weight-space programming
(WSP)—diagnosing per-channel, per-layer, and per-tap error mechanisms on a dedicated probe split
before synthesizing surgical quantization repairs—can recover speculative acceptance under heavy
compression of those non-FFN components.

## Experimental protocol and claim boundaries

- **Calibrated offline simulator (`simulate_q8_1=True`):** Verified against native `llama-server`
  (`bitdraft-runtime-v12` consistency flags) at **97.53% exact slot top-1 agreement** on both the
  unchanged `279.4 MB` release GGUF and a genuinely changed exported `16K` Q4_K shortlist GGUF,
  with `0.0` max abs diff on `W1_M` FFN reconstruction, `0` flips on zero-edit package roundtrip,
  and `−79.03 pts` on a destructive attention canary.
- **Protected splits (zero `heldout24` access):** Source-group-disjoint `PROBE / VAL / TEST` splits
  from surviving `train-final-01-fused` (48/48/48 across 6 topics, for vocab and attention) and
  surviving raw 8-tap `long-sessions-01` (30/30/30 across code and reasoning, for `fc` and
  full-model joint stacking). `WSP-TEST` is a **WSP-withheld TRAIN subset**, opened **once** on 27
  preregistered finalists after 131 `WSP-VAL` evaluations.
- **Claim boundary:** All `137–178 MB` WSP joint models are **offline compression results**
  (`offline_simulator_only`). Native GGUF size, exactness, and throughput claims apply strictly to
  the natively exported `32K/24K/16K` Q4_K shortlist GGUFs measured in `llama-server`.

## Mechanistic discoveries (`WSP-PROBE`)

1. **Two extreme activation-spike channels in attention (`ch 0` and `ch 850`):** Across layers 1–5
   `attn_qkv_in`, median channel RMS is `0.21–0.64`, while `ch 850` (`25.6–31.7`, up to **154×**
   median) and `ch 0` (`26.8–30.3`) dominate (`enc_norm_out` also spikes at `0, 850, 177`).
   Extracting `{0, 850}` on Q and `{0, 177, 850}` on K/V as exact FP16 sparse columns (`0.516 MB`
   total across 18 matrices) before weighted-ALS + full-Hessian GPTQ reduced `blk.1.attn_q`
   H-weighted RMSE **12×** (`0.644 → 0.054`) and lifted 2-bit attention by **+3.74 pts** on `VAL`.
2. **Per-tap channel-0 spikes and 53% Tap-7 energy skew in `fc.weight`:** Every target tap spikes
   at local channel 0 (`tap * 2560 + 0`, RMS up to `20.76`, kurtosis `249.5`), and **Tap 7
   (`layer 30`) alone carries 52.98%** of `fc.weight`'s output energy while Taps 0–3 (`14.8 MB`,
   half the matrix) carry only **5.64% combined** (`0.31%, 1.05%, 1.56%, 2.72%`). Putting Taps 0–4
   at 1-bit, Taps 5–6 at 2-bit, and Tap 7 at 3-bit (`col_mixed` + 16 protected columns + GPTQ +
   cross-tap sweep + `enc.output_norm` repair) shrunk `fc.weight` by **60% (`1.79 bpw`)** at
   `−0.18 pts` on `VAL` (`−0.51 pts` on `TEST`).
3. **Layer-0 attention skew:** Isolated 1-bit damage is concentrated in `blk.0.attn_output`
   (`−2.06 pts`) and `blk.0.attn_v` (`−1.79 pts`, especially KV head 5: `−0.72 pts`), while all six
   `attn_q` matrices (`35.4 MB`) show `≤ 0.15 pts` isolated 1-bit drop.
4. **Negative findings:**
   - **False-positive vocab tail contamination:** Retaining 49K noisy 1-bit tail rows scored
     `1.20 pts` *worse* on `VAL` (`41.78%`, `228.3 MB`) than dropping them outright
     (`vocab_q4k_trim_16k`: `42.98%`, `208.7 MB`).
   - **Flat residual SVD:** Rank-64 SVD captured only `8–14%` of 1-bit residual energy, so low-rank
     FP16 add-ons lost per byte to surgical outlier columns.
   - **SmoothQuant boundary on 1-bit Q/K:** Shared SmoothQuant (`α=0.35`) + exact GQA `V→O`
     smoothing + sequential ridge O-repair improved 2/3-bit attention (`42.92% → 43.03%` on `VAL`),
     but degraded 1-bit Q/K tiers (`−0.45` to `−0.69 pts`). Disabling SmoothQuant on 1-bit Q/K
     recovered the loss cleanly.

## Sealed `WSP-TEST` results (opened once)

### Full-model joint stacking (`raw:test`, 30 long code/reasoning sequences, ref = `73.17%` / `3.194 tok/rnd`)

| Model | Total storage (vs W1_M) | vs DFlash Q4_K_M | Sealed `TEST` acc | Delta vs ref (95% CI) | `tok/rnd` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release W1_M (`ctrl0_unchanged`) | 279.4 MB (0.0) | −26.7% | **73.17%** | `0.00` | 3.194 |
| `joint_ctrl_all_int2_172mb` (Control) | 171.9 MB (−107.5) | −54.9% | 61.50% | `−11.67` [`−12.88, −10.57`] | 2.844 |
| `joint_ctrl_q4trim24k_int2_160mb` (Control) | 160.1 MB (−119.3) | −58.0% | 63.00% | `−10.17` [`−11.17, −9.23`] | 2.889 |
| `qatv2_p2_ctrl_joint160` (Matched QAT ctrl) | 160.1 MB (−119.3) | −58.0% | 70.33% | `−2.83` [`−3.30, −2.30`] | 3.109 |
| **`joint_wsp_t1_178mb`** (Zero-QAT WSP) | **177.8 MB (−101.6)** | **−53.3%** | **72.00%** | **`−1.17` [`−1.57, −0.77`]** | **3.159** |
| **`joint_wsp_t2_166mb`** (Zero-QAT WSP) | **166.0 MB (−113.4)** | **−56.4%** | **71.70%** | **`−1.47` [`−1.88, −1.04`]** | **3.150** |
| **`qatv2_p2_wsp_joint_t2_166`** (Matched QAT WSP) | **166.0 MB (−113.4)** | **−56.4%** | **71.95%** | **`−1.21` [`−1.60, −0.83`]** | **3.158** |
| **`joint_wsp_t3_nosq_153mb`** (Zero-QAT WSP) | **153.4 MB (−126.0)** | **−59.7%** | **70.45%** | **`−2.72` [`−3.06, −2.31`]** | **3.112** |
| **`joint_wsp_t4_nosq_141mb`** (Zero-QAT WSP) | **141.6 MB (−137.8)** | **−62.8%** | **70.08%** | **`−3.08` [`−3.45, −2.64`]** | **3.101** |
| **`joint_wsp_t5_136mb`** (Zero-QAT WSP) | **136.9 MB (−142.5)** | **−64.1%** | **69.10%** | **`−4.06` [`−4.49, −3.64`]** | **3.072** |

### Single-component highlights (`fused:test`, 48 sequences, ref = `45.25%` / `2.356 tok/rnd`)

| Model | Storage (vs W1_M) | Mod bpw | Sealed `TEST` acc | Delta vs ref (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `vocab_q4k_trim_32k` (Native Q4_K) | 232.2 MB (−47.2) | 4.50 | **45.03%** | `−0.22` [`−0.39, −0.10`] |
| `vocab_q4k_trim_24k` (Native Q4_K) | 220.4 MB (−59.0) | 4.50 | **44.90%** | `−0.36` [`−0.55, −0.22`] |
| `vocab_q4k_trim_16k` (Native Q4_K) | 208.7 MB (−70.8) | 4.50 | 44.49% | `−0.76` [`−1.15, −0.49`] |
| `wsp_v_24k_6kcore_tp_gptq` (WSP Vocab) | 207.9 MB (−71.5) | 2.91 | **44.72%** | `−0.53` [`−0.78, −0.32`] |
| `attn_int2_g128_clip_act` (Attn control) | 233.8 MB (−45.6) | 2.25 | 40.16% | `−5.09` [`−5.84, −4.49`] |
| `qatv2_p1_ctrl_attn_int2` (QAT control) | 233.8 MB (−45.6) | 2.25 | 43.03% | `−2.23` [`−2.70, −1.81`] |
| `wsp_a1_gptq_sq035` (Zero-QAT WSP) | 234.4 MB (−45.1) | 2.28 | **43.75%** | `−1.50` [`−1.78, −1.24`] |
| `qatv2_p1_wsp_a1_sq035` (Matched QAT WSP) | 234.4 MB (−45.1) | 2.28 | **44.13%** | `−1.13` [`−1.45, −0.82`] |
| `wsp_r2_a3_combo_50mb` (Zero-QAT WSP) | 239.3 MB (−40.1) | 2.53 | **44.67%** | `−0.59` [`−0.89, −0.31`] |
| `wsp_a6_sens_36mb` (Sub-2-bit WSP) | 226.2 MB (−53.2) | 1.86 | **43.56%** | `−1.69` [`−2.18, −1.25`] |

In both matched Track C QAT pairs (80 steps × 4 grad_accum AdamW cosine polish on `WSP-PROBE`,
repacked through the canonical validator), WSP retained `+1.10 pts` (attention) and `+1.62 pts`
(full-model joint) over QAT-polished controls with non-overlapping 95% CIs, and zero-QAT WSP beat
QAT-polished controls in both tracks.

## Native `llama-server` benchmark (compact Q4_K shortlist GGUFs, 18 DEV tasks, `v12` flags)

| Exported GGUF | Actual file size | Decode tok/s | Native acc (%) | Exact outputs |
| --- | ---: | ---: | ---: | ---: |
| `Qwen3.5-4B-BitDraft-W1_M.gguf` (65K) | **279.4 MB** | **347.08** | 42.39 | 18/18 |
| `Qwen3.5-4B-BitDraft-W1_M-shortlist32k.gguf` | **232.1 MB (−47.3)** | **346.15 (−0.3%)** | 41.64 | 18/18 |
| `Qwen3.5-4B-BitDraft-W1_M-shortlist24k.gguf` | **220.3 MB (−59.1)** | **345.22 (−0.5%)** | 41.31 | 18/18 |
| `w1m_shortlist_16k.gguf` | 208.4 MB (−71.0) | 337.50 (−2.8%) | 39.76 | 18/18 |

The `32K` and `24K` shortlist variants shrink the served drafter by `47–59 MB` today with zero
custom kernels and `18/18` exact outputs; they were not rerun on the full 1,922-prompt release gate
and are published as optional compact variants alongside the unchanged `65K` primary release.

## Artifact disposition

- Harness scripts, `WSP-PROBE` workbench JSON, all 131 `WSP-VAL` ledger rows, canonical packages,
  and sealed `WSP-TEST` receipts are retained under ignored `artifacts/wsp-pillar3/`.
- Exported `32K` and `24K` compact shortlist GGUFs are staged and published under `variants/` in
  `philippesic/Qwen3.5-4B-BitDraft-GGUF`.
