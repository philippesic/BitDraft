# Zero-retraining BitDraft W1_M scales cleanly past batch one: it widens its lead over matched 4-bit at B = 2 (+5.6–6.0%), beats target-only through B = 6–8 under default dispatch, and reveals exact kernel and serving crossovers

Scaling the published `Qwen3.5-4B-BitDraft-W1_M.gguf` drafter past batch one required no
retraining—only runtime repairs (`bitdraft-runtime-v11`) for concurrent hybrid DeltaNet rollback
isolation, batched multi-slot DFlash feature handoff, and 8-slot tiling of the INT8 tensor-core
one-bit kernel (`recovered_imma<4, false>` with an `ampere_mma_available` guard).

On the RTX 5080 (Qwen3.5-4B Q4_K_M target, CUDA 13.1), four measurements define the complete
multi-slot frontier:

- **Safe multi-slot concurrency:** `bitdraft-runtime-v10` aborted on multi-slot continuous
  batching (`seq_rm` failure in `llama_memory_recurrent` when ubatches swapped active sequences
  without swapping `rs_max` or copying rollback snapshot planes `1..n_rs_seq`). `bitdraft-runtime-v11`
  completed **704/704** mixed-length concurrent requests across `B = 4` and `B = 8` with zero
  crashes, passed `B = 8` disjoint-companion cross-sequence isolation with identical tokens and
  draft counts (`58/43` across disjoint waves and between batched vs per-sequence `process()`), and
  gained **+5.98%** at `B = 4` and **+3.26%** at `B = 8` from batching multi-slot DFlash feature
  handoff.
- **Kernel slot-scaling crossover (`n = 4..64`):** On all 18 FFN projections with real DEV
  activations (0 / 31,236,096 float mismatches against an independent CPU IEEE-754 reference,
  locked 2812–2820 MHz clocks), 8-slot tiled `recovered_imma` leads `Q4_K` (`dc=0` MMVQ→MMQ) at
  `n = 4` (**2.27×**), `n = 8` (**1.93×**), and `n = 16` (**1.24×**), before `Q4_K` Stream-K MMQ
  overtakes at `n = 32` (**0.76×**) and `n = 64` (**0.54×**) because the 8-slot kernel re-reads
  one-bit weights `n/8` times. Under `GGML_CUDA_DECODE_CONSISTENT=32` (forcing 4-column `Q4_K`
  MMVQ through `n = 32`), `recovered_imma` peaks at **3.85×** (`n = 16`) and **3.77×** (`n = 32`).
- **Concurrent serving crossover (`B = 1..12`):** Under production dispatch (`dc=0`, depth 3),
  `W1_M` widens its lead over the same-data 4-bit control from **+4.5–5.1%** at `B = 1` to
  **+5.6–6.0%** at `B = 2` (the single-tile `n = 8` IMMA sweet spot), holds **+3.3–3.4%** at
  `B = 4`, and remains faster than target-only continuous batching through **`B = 6`** on mixed
  128-cap prompts (crossover `B* ≈ 6.7`) and through **`B = 8`** on decode-heavy 512-cap prompts
  (`763.6` vs `737.9 tok/s`, **1.035×** target and **+2.8%** over barely break-even 4-bit control
  at `1.007×`; crossover `B* ≈ 9.7`). Past crossover (`B = 8..12` on 128-cap, `B = 12` on 512-cap),
  target-only continuous batching decisively beats all drafters on both aggregate throughput and
  per-request ITL.
- **Exact-verification tax under concurrency:** Enabling `GGML_CUDA_DECODE_CONSISTENT=32` forces
  target verification (`B × 4` tokens) onto 4-column MMVQ while target-only runs a single 4-column
  pass at `B = 4`, compressing the profitable batch window from `B* ≈ 6.7` down to **`B* ≈ 2.6`**.

## Outcome

### 1. Multi-slot concurrency fixes and isolation verification

Auditing `llama-server` (`tools/server/server-context.cpp`), `common/speculative.cpp`,
`src/llama-memory-recurrent.{h,cpp}`, `src/llama-graph.{h,cpp}`, `device_feature_handoff_v1`,
`vocab_shortlist_v1`, and `ggml/src/ggml-cuda/w1a1.cu` identified two target-side recurrent-cache
bugs under multi-slot continuous batching plus one drafter handoff bottleneck:

1. **Missing `rs_max` swap in `llama_memory_recurrent::find_slot`:** When a multi-slot batch split
   into multiple ubatches (mixing prefill and decode), `find_slot` swapped `pos`, `src`, and
   `seq_id` between `dst_cell` and `src_cell` to keep active sequences contiguous, but did not swap
   `rs_max`, causing `post_decode → seq_rm` to abort with `failed to remove sequence`.
2. **Uncopied rollback planes in `llm_graph_context::build_rs`:** `build_rs` copied only plane 0
   of moved inactive sequences (`states_extra`), leaving rollback snapshot planes `1..n_rs_seq`
   exposed to overwrite by the active ubatch before `post_decode` rolled back the moved sequence.
   `multislot_dflash_v1` adds `s_copy_raw` / `s_copy_extra` to preserve all snapshot planes
   `p = 1..n_planes - 1` for `states_extra`.
3. **Batched multi-slot DFlash feature handoff (`common/speculative.cpp::process()`):** Previously,
   `process()` invoked `llama_process(ctx_dft)` separately per sequence (`B` separate passes over
   the 30 MB `fc` layer and 6 layers of `wk/wv` per round). `multislot_dflash_v1` verifies
   per-sequence token contiguity and batches all active sequences into one `llama_process(ctx_dft)`
   call (with `LLAMA_SPEC_PER_SEQ_PROCESS=1` opt-out control). `vocab_shortlist_v1` already
   isolated per-sequence masks via `uint64_t slot_seqs`.

| Check (`runtime-v11` unless noted) | Condition | Outcome |
| --- | --- | --- |
| Mixed-length stress (`v10-tiled`, `dc=32`, `B=8`) | 64 DEV prompts, `W1_M` | **Failed** (`seq_rm` abort at `p0=207`) |
| Mixed-length stress (`v11`, `B=4, 8`, `dc=0, 32`) | 11 runs × 64 DEV prompts (704 completions) | **704/704 passed**, 0 crashes |
| `B=8` disjoint-companion isolation (`-kvu -fa on`, `DC=2048`, `ignore_eos`) | Probe + 7 wave-A vs 7 disjoint equal-length wave-B prompts (`n_predict=64`) | **100% token equality** (`A==B` and `A==B1`) on all 5 arms; `W1_M` `max \|Δlp\| = 0.0376` (vs target `0.0599`) |
| Batched vs per-seq `process()` parity (`B=8`) | Same probe, `W1_M` default vs `LLAMA_SPEC_PER_SEQ_PROCESS=1` | Identical outputs and draft counts (`58/43` vs `58/43`) |
| Batched `process()` throughput ablation (`dev64`, `dc=0`) | `W1_M` batched vs `LLAMA_SPEC_PER_SEQ_PROCESS=1` | **+5.98%** at `B=4` (`524.8` vs `495.2 tok/s`), **+3.26%** at `B=8` (`583.5` vs `565.0 tok/s`) |

### 2. Kernel slot-scaling microbenchmark (`n = 4, 8, 16, 32, 64`)

All 18 FFN projections (6 layers: 6 joint `gate+up` `9216×2560`, 6 `down` `2560×9216`) were timed
on RTX 5080 with real served DEV activations (100 warmup, 500 repeats, 7 trials per projection;
explicit P0 warmup before each `n`, verified locked at 2812–2820 MHz SM / 14801 MHz memory). Every
output float was verified byte-for-byte against an independent CPU IEEE-754 reference compiled with
`-fno-fast-math -ffp-contract=off` (0 mismatches across 31,236,096 floats), and CUPTI activity
traces confirmed the exact CUDA kernels dispatched at every `n`.

!6-layer FFN kernel scaling across n = 4..64 (`kernel-scaling.svg` in `archive/pre-cleanup`)

| Slots `n` (`d=3` equiv.) | `recovered_imma` (µs) | `DP4A` (µs) | `Q4_K` `dc=0` (µs) | IMMA vs `Q4_K` (`dc=0`) | `Q4_K` `dc=32` (µs) | IMMA vs `Q4_K` (`dc=32`) | IMMA vs DP4A | Dispatched `Q4_K` (`dc=0` / `dc=32`) | CPU exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 4 (`B=1`) | **135.1** | 331.8 | 307.4 | **2.27×** | 307.7 | **2.28×** | 2.46× | `mul_mat_vec_q<4>` / `mul_mat_vec_q<4>` | 0 / 1,007,616 |
| 8 (`B=2`) | **148.3** | 640.9 | 286.7 | **1.93×** | 536.2 | **3.62×** | 4.32× | `mul_mat_q<8>` / `mul_mat_vec_q<4>` | 0 / 2,015,232 |
| 16 (`B=4`) | **270.3** | 1262.3 | 335.8 | **1.24×** | 1041.9 | **3.85×** | 4.67× | `mul_mat_q<16>` / `mul_mat_vec_q<4>` | 0 / 4,030,464 |
| 32 (`B=8`) | 552.6 | 2509.9 | **417.9** | **0.76×** | 2083.3 | **3.77×** | 4.54× | `mul_mat_q<32>` / `mul_mat_vec_q<4>` | 0 / 8,060,928 |
| 64 (`B=16`) | 1069.0 | 5005.5 | **579.7** | **0.54×** | 579.8 | **0.54×** | 4.68× | `mul_mat_q<64>` / `mul_mat_q<64>` | 0 / 16,121,856 |

**Mechanism:** Going from `n = 4` to `n = 8` fits inside a single `m16n8k32` MMA tile, so
`recovered_imma` reads the 1-bit weights once (`135.1 → 148.3 µs`, +9.8% for 2× tokens). Above
`n = 8`, the current kernel loops over `ceil(n/8)` separate 8-column tiles—re-reading weights 2× at
`n = 16`, 4× at `n = 32` (`4 bits/weight` read), and 8× at `n = 64` (`8 bits/weight` read).
Meanwhile `Q4_K` switches to Stream-K MMQ (`mul_mat_q`) at `n = 8` under `dc=0` and reuses each
4.5-bit weight across up to 64 columns in shared memory, overtaking 8-slot tiled `recovered_imma`
between `n = 16` and `n = 32`. A multi-tile `m16n32`/`m16n64` one-bit IMMA kernel that reuses
unpacked weights across multiple `n`-tiles would retain the bandwidth edge at `n = 32, 64`.

### 3. Concurrent serving throughput, ITL frontier, and exact batch crossover

Three controlled workloads were served in `llama-server` (`runtime-v11`, `-c 32768 -kvu -fa on`,
F16 KV, `--cache-ram 0`, SSE streaming, greedy `temperature=0`, draft depth 3):

1. **DEV-64 mixed (128-cap, `dc=0`, 2 rotated forward/reverse passes):** 64 non-thinking `role: dev`
   prompts (`≤ 3,000` input tokens, median 205) across 8 categories (tools, code, multilingual,
   structured, conversation, reasoning, writing, documents).
2. **DEV-32 decode-heavy (512-cap, `dc=0`):** 32 balanced `role: dev` prompts (`≤ 1,500` input
   tokens, 512-token output cap) from `broader120` to isolate steady-state decode from prefill.
3. **DEV-64 exact greedy (`dc=32`, 2 rotated passes):** Same 64 prompts with
   `GGML_CUDA_DECODE_CONSISTENT=32`.

!Concurrent serving throughput and ITL Pareto frontier (`serving-crossover.svg` in `archive/pre-cleanup`)

#### DEV-64 mixed (128-cap, `dc=0`, 2 rotated passes, depth 3)

| `B` | Arm | Agg. tok/s | vs Target (95% CI) | vs 4-bit ctl | Eff. ITL p50 / p95 (ms) | Stream burst ITL p95 (ms) | Accept (%) | VRAM (MiB) |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Target only | 198.2 | 1.000× | 0.685× | 4.6 / 4.7 | 4.7 | — | 4,500 |
| 1 | Released DFlash Q4_K_M | 278.5 | 1.405× (1.33–1.49) | 0.963× | 3.0 / 4.4 | 8.5 | 53.9 | 6,278 |
| 1 | Released DFlash + shortlist | 290.8 | 1.467× (1.39–1.56) | 1.005× | 2.8 / 4.3 | 8.1 | 53.8 | 6,412 |
| 1 | 4-bit control (same data) | 289.2 | 1.459× (1.38–1.54) | 1.000× | 2.7 / 4.4 | 8.1 | 53.4 | 6,412 |
| 1 | **BitDraft W1_M** | **302.3** | **1.525× (1.44–1.61)** | **1.045×** | **2.6 / 4.2** | **7.7** | 52.9 | **6,214** |
| 2 | Target only | 331.3 | 1.000× | 0.840× | 5.2 / 6.9 | 5.4 | — | 4,556 |
| 2 | Released DFlash Q4_K_M | 385.8 | 1.164× (1.11–1.22) | 0.978× | 4.4 / 6.5 | 11.5 | 53.9 | 6,580 |
| 2 | Released DFlash + shortlist | 393.7 | 1.188× (1.13–1.25) | 0.999× | 4.3 / 6.6 | 11.2 | 53.5 | 6,714 |
| 2 | 4-bit control (same data) | 394.3 | 1.190× (1.12–1.26) | 1.000× | 4.0 / 6.6 | 11.1 | 53.4 | 6,714 |
| 2 | **BitDraft W1_M** | **416.2** | **1.256× (1.18–1.31)** | **1.056×** | **3.8 / 6.0** | **10.5** | 52.3 | **6,504** |
| 4 | Target only | 460.4 | 1.000× | 0.907× | 7.3 / 10.9 | 15.0 | — | 4,658 |
| 4 | Released DFlash Q4_K_M | 498.1 | 1.082× (1.02–1.13) | 0.981× | 7.3 / 10.4 | 26.5 | 53.3 | 7,158 |
| 4 | Released DFlash + shortlist | 506.9 | 1.101× (1.04–1.15) | 0.999× | 7.0 / 10.7 | 25.5 | 53.5 | 7,298 |
| 4 | 4-bit control (same data) | 507.7 | 1.103× (1.04–1.15) | 1.000× | 6.9 / 10.1 | 25.8 | 53.4 | 7,296 |
| 4 | **BitDraft W1_M** | **524.8** | **1.140× (1.07–1.18)** | **1.034×** | **6.5 / 9.7** | **24.7** | 52.8 | **7,098** |
| 6 | Target only | 547.6 | 1.000× | 0.969× | 9.2 / 13.9 | 18.4 | — | 4,774 |
| 6 | Released DFlash Q4_K_M | 557.6 | 1.018× (0.97–1.08) | 0.987× | 9.4 / 15.0 | 39.8 | 54.4 | 7,752 |
| 6 | 4-bit control (same data) | 565.0 | 1.032× (0.96–1.08) | 1.000× | 8.9 / 14.7 | 41.3 | 53.6 | 7,882 |
| 6 | **BitDraft W1_M** | **567.5** | **1.036× (0.97–1.09)** | **1.004×** | 9.1 / 15.0 | 39.1 | 52.5 | **7,656** |
| 8 | **Target only** | **620.5** | **1.000×** | **1.083×** | **9.9 / 19.7** | **30.6** | — | **4,878** |
| 8 | Released DFlash Q4_K_M | 580.9 | 0.936× (0.88–1.00) | 1.014× | 11.7 / 20.0 | 57.9 | 53.6 | 8,312 |
| 8 | 4-bit control (same data) | 572.8 | 0.923× (0.86–0.97) | 1.000× | 12.1 / 19.5 | 56.9 | 52.6 | 8,452 |
| 8 | BitDraft W1_M | 583.5 | 0.940× (0.87–0.99) | 1.019× | 11.9 / 19.3 | 56.8 | 52.3 | 8,252 |
| 12 | **Target only** | **677.7** | **1.000×** | **1.174×** | **13.6 / 20.8** | **51.9** | — | **5,098** |
| 12 | Released DFlash Q4_K_M | 577.4 | 0.852× (0.79–0.89) | 1.000× | 16.4 / 32.9 | 80.5 | 54.7 | 9,166 |
| 12 | 4-bit control (same data) | 577.5 | 0.852× (0.77–0.89) | 1.000× | 17.4 / 31.0 | 82.0 | 53.5 | 9,304 |
| 12 | BitDraft W1_M | 568.1 | 0.838× (0.78–0.88) | 0.984× | 16.8 / 31.5 | 80.2 | 52.5 | 9,108 |

#### Decode-heavy DEV-32 (512-cap, `dc=0`) and exact greedy DEV-64 (`dc=32`)

| Workload / Mode | `B=1` (`W1_M` / `4b` / `DFl` / `Tgt`) | `B=2` | `B=4` | `B=8` | `B=12` | Exact crossover `B*` (`W1_M`) |
| --- | --- | --- | --- | --- | --- | --- |
| **DEV-32 512-cap (`dc=0`)** tok/s | **314.5** / 299.1 / 298.5 / 209.8 (`1.50×`, **+5.1%** vs 4b) | **464.7** / 438.3 / 442.0 / 370.1 (`1.26×`, **+6.0%** vs 4b) | **613.8** / 594.0 / 601.2 / 528.0 (`1.16×`, **+3.3%** vs 4b) | **763.6** / 743.0 / 769.0 / 737.9 (`1.035×`, **+2.8%** vs 4b) | 775.5 / 769.3 / 783.3 / **812.9** (`0.954×`, +0.8% vs 4b) | **`B* ≈ 9.7`** (vs `8.5` for 4-bit ctl) |
| **DEV-64 128-cap (`dc=32`)** tok/s | **300.4** / 284.8 / 276.2 / 192.2 (`1.56×`, **+5.5%** vs 4b) | **349.3** / 337.8 / 319.7 / 296.4 (`1.18×`, **+3.4%** vs 4b) | 368.2 / 355.2 / 339.7 / **432.0** (`0.852×`, +3.7% vs 4b) | 350.0 / 336.9 / 327.5 / **494.1** (`0.708×`, +3.9% vs 4b) | — | **`B* ≈ 2.6`** |

- **Does `W1_M` widen its lead over matched 4-bit or extend the batch window?** Yes, up to the
  8-slot IMMA tile ceiling: `W1_M` widens its lead over the same-data 4-bit control from
  `+4.5–5.1%` (`B = 1`) to **`+5.6–6.0%`** (`B = 2`, `n = 8` slots), keeps `+3.3–3.4%` at `B = 4`
  (`n = 16`), and extends the profitable decode-heavy window past `B = 8` (`1.035×` vs `1.007×`
  for 4-bit control, ITL p50 `8.5` vs `9.7 ms` for target) while using ~200 MiB less VRAM across
  every `B`. At `B = 12` (`n = 48` slots), 8-slot tiling falls behind `Q4_K` MMQ and the lead
  vanishes (`-1.6%` on `dev64`, `+0.8%` on `dec512`).
- **Draft depth sensitivity across `B`:** Testing `d = 1, 2, 3, 5` shows `d = 3` remains optimal
  for `B = 1..6` (`d = 5` loses 10–15% at `B = 4, 8`). At `B = 8..12`, `d = 2` matches or slightly
  edges `d = 3` (`dev64 B=8`: `587.5` vs `584.8 tok/s`; `dec512 B=12`: `785.3` vs `777.8 tok/s`;
  short-prompt `dev32 B=8`: `734.4` vs `687.5 tok/s`, +6.8%), but reducing draft depth does **not**
  rescue speculation once target-only continuous batching overtakes.

### 4. Round-time breakdown across `B = 1, 2, 4, 8`

Steady-state lockstep rounds (~23–27 full-batch rounds per cell, 64-token equal-length DEV
prefixes, `ignore_eos=True`, depth 3) were profiled with a CUPTI+NVTX instrumentation build
(`runtime-v11-prof`): Pass 1 recorded wall-clock server phases with CUDA graphs enabled; Pass 2
recorded per-op GPU kernel durations with `BITDRAFT_NVTX_NODES=1`.

!Per-round wall phase and CUPTI GPU kernel breakdown across B = 1, 2, 4, 8 (`round-breakdown.svg` in `archive/pre-cleanup`)

| Mode / `B` | Target-only step (ms) | `W1_M` / `4b` round (ms) | `round / step` (`W1_M`) | Target verify (`W1_M`, ms) | Drafter fwd (`W1_M` / `4b`, ms) | GPU FFN (`W1_M` / `4b`, ms) | GPU Attn (ms) | GPU Vocab+Sel (ms) | GPU Handoff (ms) | Host+Verify (`W1_M`, ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dc=0` `B=1` | 4.61 | **7.61** / 8.09 | 1.65× | 5.77 | **0.87** / 1.13 | **0.174** / 0.383 (**2.20×**) | 0.237 | 0.288 | 0.137 | 0.91 |
| `dc=0` `B=2` | 5.05 | **9.50** / 10.20 | 1.88× | 6.83 | **1.14** / 1.51 | **0.185** / 0.407 (**2.20×**) | 0.255 | 0.419 | 0.157 | 1.45 |
| `dc=0` `B=4` | 6.54 | **12.18** / 13.17 | 1.86× | 8.18 | **1.65** / 1.97 | **0.322** / 0.436 (**1.35×**) | 0.310 | 0.653 | 0.172 | 2.26 |
| `dc=0` `B=8` | 8.62 | **18.19** / 18.93 | 2.11× | 11.13 | **2.71** / 2.96 | 0.588 / **0.520** (0.88×) | 0.380 | 1.124 | 0.206 | 4.24 |
| `dc=32` `B=1` | 4.75 | **7.42** / 7.84 | 1.56× | 5.54 | **0.89** / 1.15 | **0.186** / 0.390 (**2.10×**) | 0.250 | 0.290 | 0.147 | 0.92 |
| `dc=32` `B=2` | 5.31 | **11.60** / 12.10 | 2.18× | 8.72 | **1.28** / 1.82 | **0.196** / 0.622 (**3.17×**) | 0.319 | 0.555 | 0.199 | 1.51 |
| `dc=32` `B=4` | 6.57 | 20.66 / 21.56 | **3.14×** | 15.55 | **2.07** / 3.02 | **0.331** / 1.101 (**3.33×**) | 0.474 | 0.981 | 0.322 | 2.95 |
| `dc=32` `B=8` | 10.82 | 40.27 / 42.13 | **3.72×** | 31.87 | **3.84** / 5.65 | **0.604** / 2.066 (**3.42×**) | 0.741 | 1.911 | 0.555 | 4.45 |

Three mechanisms explain the exact serving crossover:
1. **Live FFN matches the microbenchmark:** Inside `llama-server` (`dc=0`), `W1_M` FFN drops from
   **2.20×** faster than 4-bit at `B = 1, 2` to **1.35×** at `B = 4` and **0.88×** at `B = 8`.
2. **Host/slot bookkeeping and drafter vocab overtake drafter FFN at `B = 8`:** Host/verify
   overhead grows 4.7× (`0.91 → 4.24 ms`, 23.3% of the round), exceeding the entire drafter forward
   pass (`2.71 ms`). Inside the drafter, the 65,536-row Q4_K vocabulary head (`1.124 ms`) consumes
   48% of drafter GPU kernel time at `B = 8`.
3. **Why `dc=32` collapses past `B = 2`:** `target verify` explodes from `8.18 → 15.55 ms` at
   `B = 4` and `11.13 → 31.87 ms` at `B = 8` (`round / step = 3.14×` and `3.72×`, far above the
   `~2.6×` tokens-per-round acceptance factor).

## Scope and limitations

- Measured on one GPU (RTX 5080, 16 GiB, `sm_120a`, CUDA 13.1) and one target precision
  (`Qwen3.5-4B Q4_K_M`, SHA256 `38742092…`). NVFP4 GGUF was not locally available and was not
  tested under concurrency.
- Serving screens used `role: dev` prompts only (64 mixed prompts at 128-cap and 32 `broader120`
  prompts at 512-cap); `heldout24` and its aliases were never accessed.
- Under `dc=0` (and under `-kvu` unified KV continuous batching where concurrent KV length varies
  with request arrival order), greedy outputs can differ from single-slot `target -np 1` after
  near-tie logits—including between two repeated target-only `-np 4` runs. Exact `B = 8` greedy
  equivalence and zero cross-sequence contamination were established under fixed-length lockstep
  waves with `GGML_CUDA_DECODE_CONSISTENT=2048`.
- Adaptive depth (`d = 1, 2, 3`) and `dec512` ran in one pass per arm (DEV-64 `dc=0` and `dc=32`
  ran two rotated forward/reverse passes).
- Multi-slot DFlash requires unified KV (`-kvu`); disabling `-kvu` drops acceptance from ~74% to
  ~10%.

## Decision

**Retain and publish `bitdraft-runtime-v11` for multi-slot serving (`B = 1..6` on mixed traffic,
`B = 1..8` on decode-heavy traffic under default `dc=0` dispatch).** Publish `bitdraft-runtime-v11`
(one commit over `792fcf4e7`, 8 files / 438 lines over `v10`) to `philippesic/llama.cpp` and add
`runtime/bitdraft-runtime-v11-source.tar.gz` plus updated multi-slot guidance to Hugging Face while
keeping `Qwen3.5-4B-BitDraft-W1_M.gguf`, `control/*`, and `bitdraft-runtime-v10-source.tar.gz`
byte-identical. Recommend `W1_M` with `-np 1..4` (or up to `-np 6..8` for long-output workloads)
and disabling speculative decoding at `B ≥ 8` on short-output workloads or `B ≥ 4` when
`GGML_CUDA_DECODE_CONSISTENT=32` is required. Future high-batch work should target a multi-tile
`m16n32`/`m16n64` IMMA kernel and reducing `llama-server` per-slot host verification overhead.

## Evidence and reproduction

- **Compact structured measurements & chart inputs:** `result.json` (`result.json` in `archive/pre-cleanup`).
- **Figure regeneration:** `python3 artifacts/multislot-study/make_charts.py` regenerates
  `kernel-scaling.svg` (`kernel-scaling.svg` in `archive/pre-cleanup`), `serving-crossover.svg` (`serving-crossover.svg` in `archive/pre-cleanup`),
  `round-breakdown.svg` (`round-breakdown.svg` in `archive/pre-cleanup`), and `result.json` (`result.json` in `archive/pre-cleanup`) from the saved
  study JSONs under `artifacts/multislot-study/`.
- **Runtime changes:** `multislot_dflash_v1` in [`benchmarks/runtime_edits.py`](https://github.com/philippesic/BitDraft/blob/94c79bff21251fe1c9cec7078bfcc71406fa8828/benchmarks/runtime_edits.py),
  unit test [`tests/test_multislot_runtime.py`](https://github.com/philippesic/BitDraft/blob/94c79bff21251fe1c9cec7078bfcc71406fa8828/tests/test_multislot_runtime.py), and
  extended slot harness [`native/kernel-benchmark.cu`](https://github.com/philippesic/BitDraft/blob/94c79bff21251fe1c9cec7078bfcc71406fa8828/native/kernel-benchmark.cu).
- **Published runtime archive:** `artifacts/multislot-study/bitdraft-runtime-v11-source.tar.gz`,
  SHA256 `b1d9b6dae9c9cbb9e1805807ca19129ab9d42a97b888ac5a25624b0a824765a5`.
- **Authenticated model SHA256s:** target `38742092…`, released DFlash `83586a63…`, 4-bit control
  `acfb6351…`, shortlist `578d3019…`, BitDraft `W1_M` `5d1f4e76…`.
- **Run scripts (under `artifacts/multislot-study/`):** `verify_multislot.py`,
  `run_kernel_scaling.py`, `run_serving_crossover.py`, `run_adaptive_depth_check.py`,
  `run_round_profile.py`, and preflight `preflight.md`.

## Artifact disposition

Retained:

- **Compact evidence and figures in Git (`results/multislot-scaling/`):** `result.md`,
  `result.json`, `kernel-scaling.svg`, `serving-crossover.svg`, `round-breakdown.svg` (recomputes
  all reported tables and charts).
- **Verified model files (`artifacts/models/` and `artifacts/release/hf-staging/`):** retained as
  reusable inputs (`qwen35-4b-q4km.gguf`, `dflash-4b-q4km.gguf`, release `W1_M`, 4-bit control,
  and shortlist).
- **Study scripts, raw JSON outputs, `bitdraft-runtime-v11-source.tar.gz`, and `runtime-v11-multislot`
  build (`artifacts/multislot-study/`):** retained under ignored `artifacts/` for immediate
  reproduction and publication; large intermediate CUPTI traces (`traces/*.tsv`) were already
  removed immediately after extracting per-round statistics.

Discarded:

- Per-run raw CUPTI trace TSVs (`artifacts/multislot-study/round_profile/traces/*.tsv`), deleted
  immediately after extracting compact per-round statistics into `round_profile_results.json`.
  Exact trace replay requires rerunning `run_round_profile.py`; all reported summary numbers remain
  in `result.json`.
