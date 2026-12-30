# W1_M and WSP models

BitDraft trains compact speculative-decoding drafters for Qwen3.5-4B (target verified by `llama.cpp`, preserving exact greedy output).

## W1_M architecture

Implemented in [w1m.py](../bitdraft/model/w1m.py). Default geometry: 6 transformer layers, 8 target-feature taps (`layers 2, 6, 10, 14, 18, 22, 26, 30`), up to 16 draft slots (served at 4 slots / depth 3).

1. **Feature fusion (`fc.weight`)**: projects 8 concatenated target layers (20,480 → 2,560) into drafter context. Fused training corpora pre-compute this step (`fused.f16`) while `fc.weight` stays frozen.
2. **Block drafting**: 1 anchor token + `k - 1` mask tokens attend causally to context and bidirectionally within their own block. KV cache values round through FP16 with straight-through gradients (`cache_storage`).
3. **One-bit feed-forward (`Projection`)**: 18 FFN projections use 1 sign bit per weight (`>= 0 → +1`, STE on `[-1, 1]`), nonnegative per-row scale, per-row midpoint, learned input gain and clipping bound (default 4-bit gate/up and 8-bit down inputs; opt-in `gate_up_bits: 8` uses the same native `w1ax-v2` INT8 packing/IMMA kernels at zero runtime overhead). Opt-in `calibration.mode: "col_gptq"` (`BinaryCalibration`) fits column-abs `w1ax_gain`, gain-aware clipping, multi-pass Hessian 1-bit GPTQ signs (matching the source BF16 layer path), and residual latent initialization before `bound_latents` clamps latents to `[-1, 1]`. Opt-in [a8.py](../bitdraft/model/a8.py) (`a8-export` / `a8-verify`) flips only `ffn_{gate,up}.w1ax.bits` from `4 → 8` in place on verified A4 W1_M or WSP GGUFs (commuting byte-identically with `shortlist` and `wsp-export`, and refusing already-A8 sources).
4. **4-bit control (`FeedForwardTable`)**: replaces the 18 binary projections with F32 matrices exported via `native/quantize-table.cpp` to match Baseline's Q4_K/Q6_K tensor types byte-for-byte at update 0.
5. **Tied vocabulary & shortlists**: [shortlist.py](../bitdraft/model/shortlist.py) ranks TRAIN-only target tokens — or applies an opt-in frozen `shortlist.i32` without reranking (`--shortlist-i32`) — to emit `shortlist.i32`, `drafter-shortlist.gguf`, `drafter-shortlist-only.gguf` (`token_embd.shortlist`), or `drafter-shortlist-derived.gguf` (rebuilt at server startup from target `token_embd.weight` rows). Optional `--target` / `--quantizer` verify row equivalence and write F055 provenance plus `dflash.vocab_shortlist.target_table` (`<ggml_type_u32>:<sha256>`), verified with `shortlist-verify`.

## Weight-space programming (WSP v1)

Implemented in `bitdraft/wsp/{formats,quantize,polish,export}.py` ([export.py](../bitdraft/wsp/export.py); CLI: `wsp-polish`, `wsp-export`, `wsp-verify`) and documented at the byte level in [release/wsp/README.md](../release/wsp/README.md):

- Keeps the 18 one-bit FFN projections unchanged.
- Compresses the 24 attention matrices to 2–4 bits per weight (group size 128) with FP16 spike-channel residuals on columns `[0, 850]` (Q) and `[0, 177, 850]` (K/V), plus 4-bit Layer-0 V head 5.
- Compresses `fc.weight` across taps into 5,936 bytes/row: taps 0–3 binary-affine (1-bit), tap 4 two-plane (2-bit), taps 5–6 3-bit unsigned, tap 7 unchanged Q4_K, plus 8 FP16 tap residuals.
- Trims the tied vocabulary shortlist (e.g., 65,536 → 24,576 rows) and polishes continuous scales/residuals/norms with frozen 1-bit FFN weights (`bitdraft/wsp/polish.py`).
- `export_wsp_gguf` and `verify_wsp_gguf` support full-vocab, stored-shortlist (`rows_only`), and startup-derived (`derived_type`) bases, checking packed matrix payloads and optional byte-for-byte parity against [release/wsp/expand.cpp](../release/wsp/expand.cpp).
