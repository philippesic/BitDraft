# Release retrain: publication

## Goal

Publish the retrained one-bit W1_M drafter that passed the frozen release gate
([result](../results/release-retrain/result.md), F042). Its licence, model card, data card,
pinned runtime and reproduction route must hold up to outside scrutiny.

## Authorized

- 2026-11-28: closeout, the cards and local staging.
- 2026-11-29: Apache-2.0 for the model and the repository; private Hugging Face upload first.
- 2026-12-01: rename HE4 to W1_M across docs and repositories; remove files the release
  repository does not need while keeping development working; replace local home paths
  (the commit email stays); rework the docs; publish the runtime, tags and a release; push.
  The owner reviews on GitHub and Hugging Face. The GitHub repository stays public with its
  branches.

Not authorized: making the Hugging Face repository public, or retiring the training stores.

## Done when

- The owner has reviewed the GitHub repository and the Hugging Face card and files.
- The Hugging Face repository is public and its files match `SHA256SUMS`.
- The retirement of training stores after publication is decided.

## State

Owner: release thread. Branch `main`.

- **GitHub** `philippesic/BitDraft`: public, Apache-2.0, all branches kept. Tag `v1.0.0`
  marks the release commit (`f6b91338`). The Release page, description and topics are not set:
  the token given on 2026-12-01 authenticates but lacks Contents and Administration write on
  this repository (403). The release text is ready in the thread that made this change.
- **Runtime:** `philippesic/llama.cpp` branch and tag `bitdraft-runtime-v10` (commit
  `65053b3c5`): upstream `792fcf4e7` plus one commit of 32 files. Its tree matches
  `bitdraft-runtime-v10-source.tar.gz` (`3b01f1ab…`) file for file.
- **Hugging Face** `philippesic/Qwen3.5-4B-BitDraft-GGUF`: private, commit `b8c9c2e1`
  (2026-12-01); all eight files match the staged hashes. `artifacts/release/stage.sh`
  stages the `release/` cards, the model file (`5d1f4e76…`), the runtime tarball and
  `SHA256SUMS` into `artifacts/release/hf-staging/`.
- **Target file.** The measured target (`3874209241c9a397…`) is an earlier Unsloth Q4_K_M build
  that no longer exists in `unsloth/Qwen3.5-4B-GGUF`'s history (all 37 revisions checked
  2026-12-01). The cards name it and suggest the current Unsloth file, whose speed is not
  measured. Re-hosting the exact file (Apache-2.0, 2.8 GB) is possible if the owner wants it.
- **Large stores, retained.** `artifacts/rental/production-home` (84 GB) and
  `artifacts/rental/control-run` (69 GB). The final export and state are also on the 2080
  host; the 4-bit control's final export has no second copy.

## Next

1. The owner reviews GitHub and Hugging Face.
2. On the owner's go, make the Hugging Face repository public, and add the GitHub description,
   topics and Release page.
3. Decide the retention of the training stores.
