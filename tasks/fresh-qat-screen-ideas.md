# Which changes earn a fresh BitDraft QAT run?

## Goal

Choose the 1.3 recipe, drafter and serving settings for Qwen3.5-4B NVFP4.
Keep the FFN binary. Recover general acceptance while protecting tools and
agentic performance. Measure complete-request speed, size and time to train.
Carry fast and compact WSP options separately if neither dominates.

## Authorized

All dates are Pacific. Philip's latest decisions supersede earlier holds.

- **2026-12-30.** Philip opened 1.3 architecture brainstorming to a full
  redesign, including replacing the base model. Treat W1_A8 as a reference
  during exploration. Production choices and compute remain separate decisions.
  Shared local sketches live in `artifacts/whiteboard/board.json`.

- **2026-12-30, 11:00.** Philip locked full-A8 training & shipping and approved
  merging verified overnight wins:
  1. **Train & ship full A8 (`col_gptq`):** Use `gate_up_bits=8` with
     `calibration_policy: {"mode": "col_gptq"}` for 1.3 training (not just
     post-train A8 flip), shipping unpacked `185.1 MB` `W1_A8` with guarded
     `derived65k` shortlist as default (`130.7 MB` unpolished WSP size-only).
  2. **Merged verified wins (F091):** Unified A8/compact export stack + fast
     GGUF I/O, opt-in exact greedy B1 `b1-greedy-q8-rs-cg0` (`+1.02%..+2.95%`
     across all 128 DEV families), tools-only B1 `depth=5` (`+14.17%`), and
     verified C++ `native/target-table-guard.patch` + `native/fast-topp-v2.patch`
     (`+21%..+33%` sampled, `0` parity diffs).
- **2026-12-30.** Philip finalized the 1.3 100K dataset source policy and
  publication plan:
  1. **Option A locked:** Publish the exact 100K training dataset to a
     companion Hugging Face dataset repo later (with per-row
     `source_license` metadata and `NOTICE.md`).
  2. **Drop from 1.3 TRAIN:** `bigcode/commitpackft` and
     `allenai/WildChat-4.8M` (keep their adapters intact in
     `bitdraft/data/sources.py` for historical/eval/isolation compatibility).
  3. **Keep:** `microsoft/orca-math-word-problems-200k` (MIT).
  4. **Download & pin:** `nvidia/SWE-Hero-openhands-trajectories`
     (CC-BY-4.0, commit `150bc119e52c647216fce285fd801f16b6fd745b`, 14 train
     shards + `tools.json`) and `OpenAssistant/oasst1` (Apache-2.0, commit
     `fdf72ae0827c1cda404aff25b6603abec9e3399b`, official train split parquet).
- **2026-12-29, 15:30.** Philip settled four core decisions and approved
  benchmark activation:
  1. **100K sources:** Keep the prompt loadout intact; add permissive new
     sources (`nvidia/SWE-Hero-openhands-trajectories`, `OpenAssistant/oasst1`)
     rather than shrinking `agentic`/`multi-turn` shares.
  2. **KL / soft-target distillation:** Approved for a local screen before
     100K replay (so `soft.bin` is captured in one pass if KL wins).
  3. **100K cloud storage layout:** Defer single-2TB-NVMe vs stratified
     super-shards until close to the production QAT run.
  4. **Local disk cleanup:** Approved removing redundant 8-tap `raw`
     binaries (`layer-*.f16/.f32`) in `artifacts/foundation-1228/runs/integrated-v4/*/raw/`
     (executed: +185 GiB freed, ~219 GiB free).
  5. **Benchmarks:** Approved completing `suite13-v2` histories, assembly,
     `isolation-1.3-v2` activation, `runtime-v15` CUDA sampler qualification,
     and DEV cap/slice readiness.
- **2026-12-29, 14:40–15:10.** Philip approved datagen qualification
  (persistent `replay-fuse` Check A, `B8_qual` long/sampled Check B,
  tightened filters, full-budget prompt-cap screen) and Training #1–#4
  screens & fixes (LR floor/clip, `lw=58`/unpacked batching, chunked export
  VRAM fix, `dot+share+slice` qualification).
- **2026-12-29, 13:12.** Philip approved validating and merging the
  positive qualified speedups/improvements (0-ULP Python trainer/loader/
  export/data speedups + unified `runtime-v15` combining `fixedtop`,
  consistent `p1f1` packing with `p1f0` hard-locked off, and exact
  verification kernels).
- **2026-12-29, 12:30.** Use Neon agents for new work (supersedes the
  earlier Astra routing after Codex hit its usage limit).
- **2026-12-29, 00:18 and 00:45.** Use Astra at medium or high effort
  for new work. Continue local foundation qualification through 11 a.m.
  Complete the data screen, longer outputs, identical-model timing,
  runtime isolation, trainer numerics, local recovery, exposure and
  benchmark audits. Keep optimizations private until Philip's review.
- **2026-12-28, 12:21 and 12:30.** Investigate active batching and
  selective cache reuse. Run the data, pipeline and recipe screens.
  Validate safe local and portable execution. Defer architecture and
  quantization work. Earlier overnight optimization and draft verification
  probes remain private, including the seven changes through `398a40c6`.
- **2026-12-28, 13:41 and 14:22.** Both resets were manual after losing
  remote access. Philip approved the spare Lexar image and then resumed
  work after BIOS changes, deferring extended testing. [Both DIMMs report
  6000 MT/s](../results/local-qualification/host-diagnosis.md#december-28-restart).
  The outage and earlier corruption remain unexplained. Stop on recurrence.
- **2026-12-28, 17:01 and 21:05.** Approved space recovery freed
  191.3 GiB and then 46.1 GiB, including superseded Dec 26–27 raw layers,
  rebuildable caches and four older model downloads. Keep every new
  raw layer, token stream, fused bank, export, log and checkpoint.
  Maintain 30 GiB free above the 2% root reserve. No repartitioning.
- **2026-12-28.** Five release arms comprise target alone, stock DFlash,
  BitDraft, a trained higher-precision control and a separately trained
  one-bit competitor. Formats are open. Preserve frozen gate membership.
  Exact gate links require independent review. Clear licenses, attribution,
  privacy, secrets and redistribution before publishing anything.
- **2026-12-27.** Use the [pinned NVFP4 target](../results/local-qualification/nvfp4.md)
  for teaching, replay, calibration, selection and primary measurements.
  Keep built-in MTP off. Preserve Q4_K_M for secondary transfer and the
  v1 gate unchanged. Expand the [342-case benchmark to 428](../results/local-qualification/suite13-candidate.md)
  with 48 follow-ups, 48 long inputs and 60 agentic tasks. Preserve
  the independent reference and separate 32-prompt concurrency panel.
- **2026-12-27.** Philip provisionally accepted staged screening and
  around 14 local GPU-hours for data, flexible if justified. Favor genuine
  human turns and open sources. Select about 100K unique families from
  200K candidates in nested subsets with one supervised turn per family.
  Reserve calibration and freeze TRAIN-only ranking. Check source supply.
  The feature list remains open. Defer specialist packs. Keep DFlash 2
  and specialist evaluation in scope. The first broad pass closed Dec 27.

Provisional prompt percentages are code 20, conversation 15, reasoning 15,
agentic 12, documents 10, multilingual 8, writing 8, tools 8 and structured 4.
Aim for 55% single turn, 30% human follow-ups including 10% longer exchanges,
10% agent histories and 5% multi-step tools. Target 5–10% at 8K+ input.
The tentative domain-weighted thinking share of 42% needs review.

Keep the 5080 serialized with jobwatch. No production generation or QAT,
cloud use, uploads, publication, new cleanup or shared infrastructure changes.
Keep heldout24 and aliases out of training, calibration and selection.
Keep confirmation, public gates and reserve cases out of selection.

## Done when

Philip selects additional pre-QAT trials or retires the proposal. Production
requires independent comparisons, a complete rehearsal and a separate go.

## State

2026-12-31. [Glimmer](glimmer-recovery.md) supersedes the target discussion below.
Preserve this Qwen work as a fallback.

2026-12-30. Philip prefers reserving GCP credits for production training.
Use the 5080 and available Colab capacity for Qwen4 feasibility and
architecture screens. Target switch remains under discussion.

2026-12-30. Colab G4 screening access unconfirmed. Four allocation attempts
returned HTTP 503 via ADC. No active assignments, balance unchanged at
2,615.49 CU. Verify hardware and hourly rate on first successful allocation.

2026-12-30. Full-A8 (`col_gptq`) training, unified A8/guarded compact export + fast GGUF I/O, opt-in greedy B1 `q8_rs_cg0`, tools-only `d=5`, and verified C++ `target-table-guard` + `fast-topp-v2` patches are merged (F091). Datagen, base training recipe (`0.25×` LR + hard CE + `lw=116` + fast `w1m.py`), `suite13-v2` + `runtime-v15` wiring, GCP `bitdraft` billing kill-switch, and 100K permissive source pinning are complete.
- **Overnight 1.3 R&D & qualification (F091):** Merged full-A8 `col_gptq` training (`44.36% / 61.87% / 65.10% / 87.39%` on 2-draw v4 DEV, `0%` latency overhead), unified A8/compact export stack (`185.1 MB` `W1_A8` default; `130.7 MB` unpolished WSP size-only), full 128-family greedy B1 `q8_rs_cg0` (`+2.64/+2.95/+1.02/+2.17%`, `0/128` diffs, `+4 MiB`), tools-only B1 `depth=5` (`+14.17%`), and verified C++ `native/target-table-guard.patch` + `native/fast-topp-v2.patch` (`+21.0%` normal, `+30.1%` `top_p=0.99`, `+33.0%` B4, `+6.4%` forced tail, `0` diffs on `verifier-test`/`post_sampling_probs`/B4). See [overnight-1230-integration.md](../results/local-qualification/overnight-1230-integration.md).
- **100K permissive source pinning & audit:** Downloaded and pinned `nvidia/SWE-Hero-openhands-trajectories` (`150bc119e52c...`, 14 train shards + `tools.json`, `2.24 GiB`; all 34,269 rows verified permissive SPDX: BSD-3-Clause/MIT/Apache-2.0/BSD-2-Clause/MIT-0; `34,267` adapter-yielded / `28,999` PII-clean trajectories across `10,947` unique instances and `1,588` repos, `6,040` net-new instances vs SWE-rebench; backfilled missing `tool_call_id` on tool steps) and `OpenAssistant/oasst1` (`fdf72ae0827c...`, train parquet `37.7 MiB`; `4,471` clean human trees across `21` languages: `1,041` multi-turn, `3,430` single-turn). Recorded Option A publication plan, `commitpackft`/`WildChat-4.8M` exclusion from 1.3 TRAIN, and `orca-math` retention in `retrain-sources-v1.json` and `release/NOTICE.md`.
- **LR floor & KL distillation screen (F090):** Replayed all 967 v4 records with `soft_targets=64` (`10m`, 0-ULP exact `fused.f16`, `227.5 MB` `soft.bin`) and trained 8 fits (`0` allocator warnings, `+3.3%` KL loop overhead), scored across `1,536` 512/384-cap DEV requests (`0` mismatches). `0.125×` LR lost on every slice (`−0.44` general, `−1.27` agentic), locking **`0.25×` LR (`sign=0.001`, others=`2.5e-6`)** as the clear peak. Top-64 KL at `T=1` was a wash (`+0.28` general, `−0.37` agentic, `−0.24` tools at `α=0.25`) and `T=2` crashed `−2.7` to `−3.8 pp` — **keep hard CE (`alpha=0`), skip `soft.bin` for 100K**. Opt-in `Distillation` support remains tested in `bitdraft/`. See [kl-and-lr-floor.md](../results/local-qualification/kl-and-lr-floor.md).
- **GCP `bitdraft` billing safety & quota baseline:** Installed `gcloud` (`596.0.2`), verified approved quotas `CPUS_ALL_REGIONS = 64`, `HDB-TOTAL-GB = 8,000 GiB`, and `PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS = 1` + `GPUS_ALL_REGIONS = 1` (1 active Spot RTX PRO 6000 GPU; full `g4-standard-48` 96 GB VRAM in `us-central1-{b,c,f}`, fractional `g4-standard-24` 48 GB VRAM in `us-central1-b` only). Hardened & versioned the free-tier Gen2 `billing-killswitch` in `cloud/billing_killswitch/` (deploy with `--retry` / `RETRY_POLICY_RETRY`) wired to both live budgets (`$400` credit budget hard stop at `>= $390 / 97.5%`, `$350` NOOP; `$1/mo` uncovered fires at `>= $0.50 / 50%`) to delete active + `TERMINATED` Spot VMs, clean up detached `labels.bitdraft-disposable=true` disks, and keep billing unlink off on checkpoint-archive projects.
- **Datagen qualification & full-budget weighting (F088):** Persistent single-step `bitdraft replay-fuse` (`0a94c243`) verified 0-ULP byte-identical on 64 real NVFP4 records (`145,021` tokens, `3,208.4` tok/s → `17.7h`/100K on 5080, `<1.5 GiB` scratch). `B8_qual` writer verified `24/24` exact vs `B1_ref` across caps `384`–`1536` and seeded sampling (`403.7` tok/s, `2.20×` B1, `~31.5h`/100K on 5080). Full-budget prompt caps (`D_cap128_think384`, `D_cap128_all`, 1,024 512/384-cap DEV req) hurt general (`−0.56` to `−0.87 pp`) with no tool gain — **keep natural weighting (`C_core`)**. Vetted permissive 100K additions: `nvidia/SWE-Hero-openhands-trajectories` (CC-BY-4.0) and `OpenAssistant/oasst1` (Apache-2.0). See [datagen-qualification.md](../results/local-qualification/datagen-qualification.md).
- **Training #1–#4 screens & fixes (F089):** 12 fits + 2,048 512/384-cap DEV req (`0` mismatches):
  - **`0.25×` LR (`sign 0.001`, others `2.5e-6`)** beat `0.5×` on general (`+0.33 pp`), thinking (`+0.83 pp`) and agentic (`+1.32 pp`) across both draws with zero tool loss — still on the bottom edge (`0.125×`/`0.18×` next). Keep `clip=1.0` default.
  - **`logical_windows=116` cleared:** `T_unpacked` (`lw=None`) tied `lw=116` dead even (`agentic −0.01 pp`); reject `lw=58` (`+23%` slower, `−0.43 pp` general).
  - **Export VRAM fix (`0a94c243`):** **0/16** CUDA allocator warnings across Phase 1+2 (down from 20/20); bit-exact 5080 repro of `d1-s8101-C_core` GGUF (`058b6783...`).
  - **Fast W1_M (`dot+share+slice`, unsliced cal):** **+17.5% train speed** (`330.1s` vs `387.9s`), **−504 MiB peak VRAM**, quality parity on all 4 slices — **promoted to `bitdraft/model/w1m.py`**.
  See [training-recipe-screen.md](../results/local-qualification/training-recipe-screen.md).
- **Benchmarks & `suite13-v2` activation:** Qualified `runtime-v15` CUDA `verify-sampler` (`10,000` trials, `8/8` cases, `returncode=0`). Extended `_dev_bindings` to caps `128/512/1024/1536`. Fixed duplicate-`instance_id` bug in `suite13_candidate.py`/`suite13_data.py` (7/30 `swe-rebench` rows; new `CANDIDATE_HASH = 45f1ba46fc14...`), sealed 32 NVFP4 first-turn histories (`16` cap hits), assembled `artifacts/suite13-428-v2-ready`, passed independent `isolation-1.3-v2` review (`96/96` frozen gate links clean, `0` hits on 32 WildChat follow-ups), and verified `expanded_roster()` end-to-end across `public`, `batch`, and `reference` (`1,144` tasks).
- **Merged 0-ULP speedups & `runtime-v15` (F087):** Merged verified 0-ULP Python speedups and unified `runtime-v15` (`fixedtop` + consistent `p1f1` packing with `p1f0` hard-locked off + exact verification kernels), lifting B2/B4/B8 W1_M by `+23.5%/+55.6%/+71.0%` with zero drift.
- **Earlier foundation screens (F072–F086):** Keep [min3](../results/local-qualification/recipe-admission.md), [mixed teaching](../results/local-qualification/core-data.md), [natural weighting](../results/local-qualification/prompt-weighting.md), and current [human mix](../results/local-qualification/human-followups.md). Launch timing noise `<0.85%` (F083). All three 5080 local recovery drills passed (F086).

**Data boundary.** Use only [v4](../results/local-qualification/isolation.md#december-28-generated-answers)
with active `isolation-1.3-v2` clearance (`artifacts/isolation13/current.json`,
`suite-dev` quarantined), 2,321 answer streams including 32 calibration
views, six fit banks and 184 approved DEV families. Preserve 243 confirmation
cases, the 256-window calibration digest and the 65,536 fixed IDs. Keep all
15 affected DEV cases, the 52-case suite DEV panel and the original F053
bank outside comparisons.

**Release boundary.** Candidate v2 (`CANDIDATE_HASH = 45f1ba46fc14...`,
`artifacts/suite13-428-v2-ready`) is assembled and cleared for `public`,
`batch`, and `reference` under `isolation-1.3-v2` (`96` exact gate links).
Before final 5-way release runs on `runtime-v15`, add `runtime-v15` manifest
support to `suite13.py`/`suite13_run.py`, lock 1.3 release verdict criteria,
and re-audit isolation against the final 100K production inventory and
release models.

**Retention.** Preserve `artifacts/foundation-1228/`, `artifacts/screens-1229/`,
`artifacts/datagen-qual-1229/`, `artifacts/suite13-428-v2-ready/`,
`artifacts/runtime-v15/`, `batch-1228/`, `overnight-1228/`, `broad-1227/`,
`overnight-1226/` and `review-1226/` through Philip's decision. Keep
historical Q4 and NVFP4 inputs. The [100K fused bank](../results/local-qualification/training-capacity.md)
projects to ~976–1,182 GiB; defer cloud storage layout (single 2 TB NVMe vs
stratified super-shards) until right before production QAT.

## Next

1. **Remaining pre-100K screens (selective, 5080 + Colab `--auth=adc`):**
   - Test calibrated full-A8 under unpolished WSP (`130.7 MB`) and diagnose
     the `−1.15 pp` agentic baseline gap + `ffn_down` clip ablation (`documents`/`reasoning`).
   - Qualify `gdn-replay` (`+5.48%` / `−146 MiB` early B1 general) across all
     slices and against `q8_rs_cg0`; isolate `mmvq_glu` and GPU sampler V3.
   - Explore untested architecture levers (depth/width, recurrent refinement,
     shared layers, layer-split precision) using Colab L4 (`--auth=adc`) overflow.
2. **100K bank selection & isolation:** Finish the 100K-in-500K production
   prompt bank build and bidirectional isolation audit from the pinned 1.3 sources.
3. **Cloud readiness & release verdict:** Promote `runtime-v16` (`v15` +
   `target-table-guard` + `fast-topp-v2`), confirm `$400` GCP credit & Spot
   rehearsal gate, lock 1.3 release verdict rules, and run the 5-way rehearsal.

The full original trial designs, unapproved 25–40 GPU-hour proposal and
superseded handoffs are preserved at `ca8a46b2:tasks/fresh-qat-screen-ideas.md`.
Use the [findings index](../FINDINGS.md) for measured outcomes.
