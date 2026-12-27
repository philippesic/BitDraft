# W1_M and WSP models

BitDraft trains compact speculative-decoding drafters for Qwen3.5-4B (target verified by `llama.cpp`, preserving exact greedy output).

## W1_M architecture

Implemented in [w1m.py](../bitdraft/model/w1m.py). Default geometry: 6 transformer layers, 8 target-feature taps (`layers 2, 6, 10, 14, 18, 22, 26, 30`), up to 16 draft slots (served at 4 slots / depth 3).

1. **Feature fusion (`fc.weight`)**: projects 8 concatenated target layers (20,480 → 2,560) into drafter context. Fused training corpora pre-compute this step (`fused.f16`) while `fc.weight` stays frozen.
2. **Block drafting**: 1 anchor token + `k - 1` mask tokens attend causally to context and bidirectionally within their own block. KV cache values round through FP16 with straight-through gradients (`cache_storage`).
3. **One-bit feed-forward (`Projection`)**: 18 FFN projections use 1 sign bit per weight (`>= 0 → +1`, STE on `[-1, 1]`), nonnegative per-row scale, per-row midpoint, learned input gain and clipping bound (4-bit gate/up inputs, 8-bit down inputs). `bound_latents` initializes latents scaled by `multiple × row mean |w|` and clamps them to `[-1, 1]` after each step.
4. **4-bit control (`FeedForwardTable`)**: replaces the 18 binary projections with F32 matrices exported via `native/quantize-table.cpp` to match Baseline's Q4_K/Q6_K tensor types byte-for-byte at update 0.
5. **Tied vocabulary & shortlists**: [shortlist.py](../bitdraft/model/shortlist.py) ranks TRAIN-only target tokens to emit `shortlist.i32`, `drafter-shortlist.gguf`, `drafter-shortlist-only.gguf` (`token_embd.shortlist`), or `drafter-shortlist-derived.gguf` (rebuilt at server startup from target Q6_K rows).

## Weight-space programming (WSP v1)

Implemented in `bitdraft/wsp/{formats,quantize,polish,export}.py` ([export.py](../bitdraft/wsp/export.py); CLI: `wsp-polish`, `wsp-export`, `wsp-verify`) and documented at the byte level in [release/wsp/README.md](../release/wsp/README.md):

- Keeps the 18 one-bit FFN projections unchanged.
- Compresses the 24 attention matrices to 2–4 bits per weight (group size 128) with FP16 spike-channel residuals on columns `[0, 850]` (Q) and `[0, 177, 850]` (K/V), plus 4-bit Layer-0 V head 5.
- Compresses `fc.weight` across taps into 5,936 bytes/row: taps 0–3 binary-affine (1-bit), tap 4 two-plane (2-bit), taps 5–6 3-bit unsigned, tap 7 unchanged Q4_K, plus 8 FP16 tap residuals.
- Trims the tied vocabulary shortlist (e.g., 65,536 → 24,576 rows) and polishes continuous scales/residuals/norms with frozen 1-bit FFN weights (`bitdraft/wsp/polish.py`).
- `export_wsp_gguf` writes `dflash.wsp.version = 1` GGUF files verified byte-for-byte against [release/wsp/expand.cpp](../release/wsp/expand.cpp).
