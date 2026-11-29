# Release retrain: publication

## Goal

Publish the retrained one-bit HE4 drafter that passed the frozen release gate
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

## Next

The owner decides:

1. the licence (Apache-2.0 recommended);
2. the Hugging Face repository name;
3. whether the copyright line in `NOTICE.md` should use another name;
4. the go to upload and to make the GitHub repository public, if it is not public already.

Then run `stage.sh` again, upload, verify the hashes and add `LICENSE` to the repository.
