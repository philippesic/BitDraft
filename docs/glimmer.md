# Glimmer development

Muse-Glimmer-1.5-30B is the active development target. The existing Qwen3.5-4B
release and commands remain available. Qwen4 development is paused. The goal is
a smaller drafter at or above matched DFlash 2 complete-request throughput.
Neither the architecture nor a production training bank has been selected.

## Target and training status

2026-12-31. Use [Unsloth Muse-Glimmer-1.5-30B-NVFP4.gguf](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-NVFP4.gguf)
for development and training supervision. The local file lives under
`artifacts/recovery/local-nvfp4/models`. Its SHA-256 is
`5d663ba8062efe86452504283ce17ade96e9696582b7a2e82a712dfb21308a24`.
The [serving probe](../native/glimmer/README.md#filled-contexts-on-the-rtx-5080)
has run this target. The training pipeline still needs an end-to-end test
with this GGUF, its shared tables and a fixed capture schedule. The
existing `glimmer writer` uses Meta safetensors and the packed training
reader expects synthetic reference captures. Preserve their separate
provenance. Benchmark drafters across targets later, checking each
against its own target-only output.

## From a fresh checkout

Run these from the repo root on Linux. The synthetic checks require no GPU,
downloaded model, existing captures or network after the environment is installed.

```bash
uv sync --locked --group check --extra numerical --no-build
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" -m bitdraft glimmer status
"$py" -m bitdraft glimmer smoke
"$py" -m bitdraft glimmer data smoke-e2e artifacts/glimmer/example --records 12 --hidden 256
"$py" -m bitdraft glimmer data budget --records 10000 --mean-tokens 1512
```

Choose a fresh output path for each smoke. The trainer check covers synthetic
calibration, W1A4 and W1A8 updates, fresh-process restart, export, reload and
greedy selector parity. Data smoke exercises disjoint selection, a synthetic
writer, feature storage, replay and integrity checks. The checks are distinct.
[The packed data test](../tests/numerical/test_glimmer_data_packed.py) also
packs synthetic five-tap features and trains, saves and resumes on that corpus.
Run `./check --full` for the full portable suite.

## Maintained entrypoints

| Area | Source | How to use it |
| --- | --- | --- |
| Architecture | [DFlash 2](../bitdraft/glimmer/trainer/dflash2_model.py) | `DFlash2Geometry.glimmer_official()`, raw draft scores, convolution and learned top-16 selector |
| Quantization | [Calibration](../bitdraft/glimmer/trainer/dflash2_calibration.py) and [export](../bitdraft/glimmer/trainer/dflash2_gguf.py) | `calibrate_dflash2`, `export_dflash2_w1ax`, `reload_dflash2_w1ax` |
| QAT | [Trainer](../bitdraft/glimmer/trainer/dflash2_trainer.py) | Pass a model, corpus and width-bound config to `DFlash2Trainer`. See [examples](../tests/numerical/test_glimmer_trainer.py). |
| Data | [Data CLI](../bitdraft/glimmer/data/cli.py) | `python -m bitdraft glimmer data --help` for screen planning, write, replay, corpus verification and parity |
| Training input | [Packed reader](../bitdraft/glimmer/data/packed.py) | `PackedCorpus.open` takes a sealed synthetic training archive, its expected digest and a sampling policy. Verify masks, identities, source and codec before sampling. |
| Runtime | [Native build](../native/glimmer/README.md) | `python -m bitdraft glimmer runtime verify` checks six source trees. Append a local llama.cpp repository for offline verification. |
| Mixed precision | [Hybrid exporter](../bitdraft/glimmer/hybrid.py) | `glimmer hybrid BINARY MATCHED OUTPUT`, optionally `--part up_down` or `--part last` |
| Evaluation | [Prefix metrics](../bitdraft/glimmer/evaluation.py) | `glimmer score JOB_DIR` verifies the saved raw fingerprint, fixture identities, evidence digests and top-16 choices at both depths. |
| Historical workflows | [Catalog](../glimmer/README.md) | `glimmer stage` installs missing files without overwriting existing assets or executing experiments. |

Keep the five raw features for research. Inputs 2, 14, 26, 38 and 50 in GGUF
correspond to output indices 1, 13, 25, 37 and 49 in the official HF model.
Group INT8 by 128 elements and compare to BF16. Fused storage binds the choice
of projection. Use true block widths 4 and 6 for depths 3 and 5. A wider
noncausal forward truncated after execution can change earlier proposals.

## Assets and the original experiments

`glimmer status` checks the tracked source pins and reports file presence.
Model verification reads approximately 23 GiB. Download only when needed.
Weights, tokenizer assets, generated labels and binaries remain local.

```bash
py=.venv/bin/python
"$py" -m bitdraft glimmer stage
# On a machine missing the official assets, fetch the pinned revisions first.
"$py" artifacts/glimmer-production/fetch_and_verify.py all
"$py" -m bitdraft glimmer verify-models
```

The optional CUDA reference writer also needs its dedicated dependency directory.
Install into a new location once from the staged lock with
`uv pip install --python .venv/bin/python --target artifacts/recovery/official-run/deps --no-deps -r artifacts/recovery/official-run/deps.lock`.
The `glimmer writer` entry forwards the staged reference writer's arguments.
Use `glimmer writer tests` for its fixture checks. It validates the original
environment, model checksums and source pins for real runs. A reviewed source
requires separate audit, review and tokenized screen digests. Use jobwatch
for GPU work. Never use IQ3 for generation of training data, labels or calibration.

The following commands require the named local controls. They do not download
assets or launch GPU work. The output path must be new.

```bash
R=artifacts/recovery
py=.venv/bin/python
"$py" -m bitdraft glimmer hybrid "$R/raw-head/v1/w1a8-Q4_K.gguf" "$R/raw-head/v1/matched-Q4_K.gguf" artifacts/glimmer/down.gguf
"$py" -m bitdraft glimmer score "$R/candidate-replay/replay-02"
"$py" -m bitdraft glimmer audit
```

`audit` replays the saved controls with their original project lock in a
temporary directory and uses the current interpreter. The new numerical
environment adds safetensors. Running the old shell check directly from the
current project intentionally fails its original lock pin.

`glimmer candidate PATH.gguf replay-NN` uses the retained 5080 runtime and
jobwatch. It needs a new numeric job suffix, the exact original executable,
sealed captures, base model and BF16 tables. It supports matching five-layer
shared-head W1A8 exports only. It will reject mixed profiles and new shapes.
The hybrid needs the native down loader or the NVFP4 profile. Offline scores
on three overlapping synthetic streams cannot certify live acceptance.

## Development boundary

[Overnight results](../results/local-qualification/glimmer-1231.md) cover measured
optimizations and unsuccessful approaches. The provisional 10K selection lacks
1,200 intended agentic rows. Historical exclusions and target equivalence remain
open. Neither the private historical inputs nor old experiment outputs can be
regenerated by checking out source. Keep the existing artifacts and local snapshots.
