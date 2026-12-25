# 4-bit control drafter

`Qwen3.5-4B-DFlash-4bit-control-Q4_K_M.gguf` is the same-data four-bit control for
the original W1_M. Both used the same shortlist and training budget. The updated WSP
file also changes attention, feature fusion and the vocabulary table, and includes
additional calibration and training. Its comparison measures the combined update.

- **What it is:** the released DFlash drafter
  ([z-lab/Qwen3.5-4B-DFlash](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash)) with its own
  architecture and 4-bit feed-forward tables, fine-tuned from the same start, on the same
  training data and for the same 825,000 updates as W1_M. It had not fully plateaued by its
  stopping rule at that point.
- **File:** 381.5 MB, Q4_K_M, SHA256
  `acfb6351275ea5e735c47758aaa63254805eb720575427aa0b13578244bb2fd9`. Its internal GGUF name
  reads `Qwen3.5 4B DFlash`, inherited from the DFlash conversion.
- **Shortlist:** `shortlist.i32`, the 65,536 token IDs W1_M drafts over, as little-endian
  32-bit integers (SHA256 `578d301972652854765beb3c1b75bf176aa23999f04b6bced283e2436ba6f406`).
  The control was measured with it.
- **Interpretation.** Compare this control against original W1_M to isolate the feed-forward
  change. Compare WSP against original W1_M to measure the model update.

Run it with the BitDraft runtime exactly as W1_M, adding the shortlist:

```sh
GGML_CUDA_DECODE_CONSISTENT=32 llama-server -m Qwen3.5-4B-Q4_K_M.gguf \
  -md control/Qwen3.5-4B-DFlash-4bit-control-Q4_K_M.gguf --spec-draft-shortlist control/shortlist.i32 \
  --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  -np 1 -ngl 99 -ngld 99 -c 32768 -fa on --jinja
```

Licence: Apache-2.0, with the same training data attributions as W1_M (`NOTICE`, `DATA_CARD.md`).
