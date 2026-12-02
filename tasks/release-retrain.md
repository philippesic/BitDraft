# Release retrain: publication

## Goal

Publish the retrained one-bit W1_M drafter that passed the frozen release gate
([result](../results/release-retrain/result.md), F042). Its licence, model card, data card,
pinned runtime and reproduction route must hold up to outside scrutiny.

## Authorized

The owner said on 2026-11-28: "lets just wrap up right now, model card, huggingface/repo prep,
etc". That covers closeout, the cards and local staging. It does not cover uploading, making the
repository public, choosing the licence or retiring the training stores: each needs an
explicit go.

## Done when

- The owner has chosen the licence and given the go to publish.
- The staged files are uploaded to Hugging Face and their hashes match `SHA256SUMS`.
- The GitHub repository has the matching README, FINDINGS and licence.
- The retirement of training stores after publication is decided.

## State

Owner: release-retrain thread. Branch `main`. Closeout done on 2026-11-28: result, FINDINGS
F042, README status and the support boundary.

- **Release package.**
  - Tracked in `release/`: `README.md` (the Hugging Face model card, licence field Apache-2.0
    as proposed), `DATA_CARD.md`, `NOTICE.md` (staged as `NOTICE`) and `RUNTIME.md`.
  - Staged by `artifacts/release/stage.sh` into `artifacts/release/hf-staging/` (304 MB): the
    cards, Apache-2.0 `LICENSE`, the release file hardlinked (`5d1f4e76…`), the runtime v10
    source tarball (`3b01f1ab…`; llama.cpp source only, no NVIDIA headers) and `SHA256SUMS`.
- **Licence basis.** The DFlash start (`z-lab/Qwen3.5-4B-DFlash`), the GGUF conversion
  Baseline came from (`Anbeeld/Qwen3.5-4B-DFlash-GGUF`) and Qwen3.5-4B are all Apache-2.0
  (Hugging Face metadata, 2026-11-28). Training data duties are CC BY 4.0 and ODC-BY
  attribution, carried in `NOTICE`. SPEED-Bench prompts and outputs must not be
  redistributed.
- **Follow-ups done (2026-11-29, owner go):**
  - attribution on general: stock with the shortlist 1.049×; release over it 1.009×;
  - built-in head 0.947×;
  - NVFP4 general 1.061×;
  - clean install reproduced 120 tool-call outputs exactly;
  - serving numbers.

  All are in the result. Still unmeasured: stock with the shortlist on tool calls and agentic
  replay, NVFP4 beyond general, and concurrency.
- **Large stores, retained.**
  - `artifacts/rental/production-home` (84 GB) and `artifacts/rental/control-run` (69 GB).
  - The final export and state are also on `pstack-2080:~/bitdraft-release-backup-20261127/`.
  - The 4-bit control's final export has no second copy.
- **Machine.** Three GPU-load faults since 2026-11-25: two Xid 79 faults and one hard reset.
  A warm reboot once hung for 28 minutes. Proposed: an RTC-wake cold power-off watcher plus
  Wake-on-LAN (`enp9s0`, currently `Wake-on: d`). Waiting for the owner.

Owner decision 2026-11-29: the release licence is Apache-2.0; push to a private Hugging Face
repository first. Uploaded the same day to `philippesic/Qwen3.5-4B-BitDraft-W1_M-GGUF`, private,
commit `8b58e200`.

Owner decision 2026-11-29: the release file is named `Qwen3.5-4B-BitDraft-W1_M.gguf` (W1_M: one-bit
feed-forward weights, the rest mixed higher precision) and the Hugging Face repository is
renamed to `philippesic/Qwen3.5-4B-BitDraft-GGUF`; the content and hash are unchanged. Re-uploaded
private as commit `3a20adb0`; all files match `SHA256SUMS`. All eight files match the staged hashes (the model file is `5d1f4e76…`); the
card metadata reads `apache-2.0` with base model `z-lab/Qwen3.5-4B-DFlash`.

Owner decisions 2026-11-29: the GitHub repository is also Apache-2.0 (`LICENSE.txt` added); the
copyright name stays "Philip Pesic"; the owner reviews the READMEs and cards before anything is
made public. The GitHub repository was deleted and recreated the same day to clear a stale
`@cursoragent` contributor entry. All 62 refs were pushed again at unchanged commits, and the
backup is in `artifacts/archive/github-mirror-20261129/` and on the 2080. The `IQ1_S` gate
(Baseline BF16 quantized with real TRAIN activation statistics, calibrated depth 3) runs as job
`iq1s-gate`.

## Next

1. The owner reviews the GitHub README, `release/` cards and the result page.
2. When `iq1s-gate` finishes, add its table to the result and the model card, then stage and
   upload to the private Hugging Face repository again.
3. On the owner's go, make the Hugging Face repository public.
