# Glimmer development

Muse-Glimmer-1.5-30B is the active development target. The existing Qwen3.5-4B
release and commands remain available. Qwen4 development is paused. The goal is
a smaller drafter at or above matched DFlash 2 complete-request throughput.
BitDraft Dev is the existing down-only hybrid. The next architecture is open.

[January architecture screen](../results/local-qualification/glimmer-architecture.md)
covers the audited 3K captures and diagnostic models. See [placement](../results/local-qualification/glimmer-placement.md)
before selecting a runtime. Keep Q4_0 KV as the local control. Compact Dev
failed greedy parity at 32K Q8_0 KV on a 512-token reply.

## Target and training status

2026-12-31. Use [Unsloth Muse-Glimmer-1.5-30B-NVFP4.gguf](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-NVFP4.gguf)
for development and training supervision. The local file lives under
`artifacts/recovery/local-nvfp4/models`. Its SHA-256 is
`5d663ba8062efe86452504283ce17ade96e9696582b7a2e82a712dfb21308a24`.
The [serving probe](../native/glimmer/README.md#filled-contexts-on-the-rtx-5080)
has run this target. The [native screen](../native/glimmer/probes/glimmer_capture.cpp) generates
greedy or seeded temperature/top-p continuations. The TRAIN screen uses
one sequence, 18,432 context, Q4_0 GPU KV, causal Flash Attention and
64-token prefill with breaks at 64 and four remaining tokens to match
server checkpoints. Earlier flat prefill diverged on all ten greedy prompts.
Use the [parity probe](../native/glimmer/probes/prefill.py) after changes. The legacy Glimmer writer uses Meta safetensors and
the original packed reader uses synthetic captures. Keep these separate.

### Running an architecture screen

Use watched jobs for GPU work. Build the helper against the nvfp4-kv
[profile](../native/glimmer/README.md). The local development commands use
the retained consistent libraries and qualified tokenizer. Set the module's
LIB path for another matching build and verify target-only parity again.
The overnight build is `capture-v2`. The runtime builder names this executable
`helpers/glimmer_capture`. Keep the older `capture`, `rows` and `fit1` out of training.
Use the [current supervision selection](../results/local-qualification/glimmer-supervision.md)
for new work. The 128, 256, 1,000 and 3,000 row audits select ordered
subsets of the same 3K. Keep old audits only for replay. Physical
directories use zero-based indices into the pinned 100K TRAIN file.
Capture ranges are half-open. Never recapture or overwrite an existing row.

```sh
py=.venv/bin/python
out=artifacts/glimmer/night
data="$out/supervision-v2"
PYTHONPATH=artifacts/recovery/official-run/deps "$py" -m tools.glimmer_answers \
    "$out/dev" "$out/recheck-128.json" --count 128 --indices "$data/indices-128.json"
```

The [audit](../tools/glimmer_answers.py) exits nonzero for quarantine
or invalid data. Read the report. Resolve integrity failures and exclude
quarantined rows before fitting. Report positions index `train_indices`.
A clean reasoning-only segment stopped at its cap can supply draft labels.
Keep `draft_only` out of answer evaluation along with all other entries
in `answer_quarantine`. Use only anchors with three observed future tokens.
Keep sampled continuations distinct from
greedy labels. The capture stores the final lookahead separately and
excludes EOG from generated IDs. Five INT8 tap streams have independent
scales fitted only on each prompt. The first eight rows also retain BF16.
Raw FP32 files are temporary until the packed row has passed readback.
Verify the expected row hash independently before the single-row fit.

```sh
"$py" -m tools.glimmer_fit "$out/fit2" "$out/dev/000001/row.json" "$digest"
"$py" -Bu native/glimmer/probes/panel.py real02 --export "$out/fit2/fit.gguf"
"$py" -m tools.glimmer_probe "$out/dev" "$out/probe.json" --rows 128 \
    --audit "$data/audit-128.json" --epochs 6 --seeds 13 37
"$py" -m tools.glimmer_history "$out/dev" "$data/audit-128.json" 128 "$out/history.json"
```

The two-update frozen-sign fit checks resume, export and reload. The
HTTP panel checks live greedy IDs, text and stops. V2 resolves family
aliases across all qualified TRAIN rows before selecting any subset.
V1 retains its original 3K fold assignments for replay. The architecture probe
defaults to a TRAIN-only classifier over a fit-only shortlist. Pass
`--full-head` for the actual 202,048-row output table expanded to BF16
and a fixed random projection of the input embeddings. The history diagnostic
masks past state access in frozen BitDraft Dev and keeps slot attention.
Use `--windows 32 --layer-sweep` to cap history by layer within the native
window. Use `--selector-sweep` for candidate width and path policies.
Use `--probe-fold` with the same window count, row count and audit as the
architecture probe to score precisely its diagnostic anchors instead of
evenly spaced starts. Use `python -m tools.glimmer_aux DIR` to make three smaller GGUFs.
Compare one against the frozen control using `--variant DIR/Q4_0` with the
same windows, or pass `--export DIR/Q4_0/dev.gguf` to the HTTP panel.
For explicit [GPU placements](../native/glimmer/README.md#filled-contexts-on-the-rtx-5080)
append `--placements custom gpu_fc gpu_fc_attn gpu_body`. Add
`--extra-matched` to also run the three-layer offload control at 8K.
Use `--answer 384` for longer replies. Use `--audit RUN` separately to replay the saved panel including placements.
Neither offline measurement establishes live throughput or generalization.
See the [literature review](../results/local-qualification/glimmer-architectures.md)
and [width measurements](../results/local-qualification/glimmer-width.md).

## Prompt qualification

Use the [prompt audit record](../results/local-qualification/glimmer-bank.md)
for the exact manifest, coverage limits and sample sizes. The 500K pool is
candidate material. Use `bank-v2/supervision-v2.json` for capture status
by pool ordinal. Keep the same audited indices across fits. The original
prompt prefixes predate gap filling. Independent evaluation needs disjoint
families. Never score generalization
on these screens. Keep the original calibration records excluded. The new reserve
is TRAIN-only and mutually excluded from fitting.

Run the following CPU checks from the repository root. Use jobwatch for long
runs. Preserve the private local assets and never overwrite an existing output.
For a fresh audit directory set `out` to a new path. Read the expected digest
from the tracked audit record independently of the local manifest.

```sh
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
py=.venv/bin/python
root=artifacts/glimmer/bank-v2
out="$root/recheck"
mkdir -m 700 "$out"
"$py" -m tools.glimmer_parity "$root/qualified" "$digest" "$out/parity" &&
"$py" -m tools.glimmer_verify "$root/qualified" "$digest" "$out/parity" "$out/verified.json"
```

Only a successful final verifier exit qualifies the prompt bytes against the
recovered references. The audit reads the frozen recovery files, source and
token receipts and compiled tokenizer. Rebuild the CPU vocabulary helper from
the matching local runtime when needed.

```sh
S=artifacts/glimmer/serving/pin/src
B="$PWD/artifacts/glimmer/serving/coherent/build/bin"
g++ -O2 -std=c++17 native/tokenize.cpp -I"$S/include" -I"$S/common" \
  -I"$S/ggml/include" -I"$S/vendor" -L"$B" -Wl,-rpath,"$B" \
  -lllama-common -lllama -lggml -lggml-base -o "$root/tokenize-v2"
```

For a full reconstruction in a fresh checkout with the private assets restored,
create `$root` first and use these steps before the parity run. These scripts
refuse the wrong candidate snapshot. The first pass uses the pinned local
tokenizers 0.23.3 dependency. The second tokenizer uses the Unsloth model
vocabulary, the same rendered prompt and no extra BOS. The sole accepted
template variant drops the final newline from the pinned file.

```sh
export TOKENIZERS_PARALLELISM=false
PYTHONPATH=artifacts/recovery/official-run/deps "$py" -m tools.glimmer_tokens "$root/tokenized" &&
"$py" -m tools.glimmer_sources &&
"$py" -m tools.glimmer_review "$root/review2" &&
"$py" -m tools.glimmer_bank "$root/qualified"
```

The builder reports pending review. It never approves answers, certifies
historical isolation or launches the teacher. Before comparing trained models,
measure actual continuation lengths, early stops, valid supervised windows and
loss weights by domain. Audit generated answers separately.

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
optimizations and unsuccessful approaches. The qualified 10K replaces the provisional
selection. Its 1,200 agentic prompts use synthetic terminal histories. Historical exclusions and target equivalence remain
open. Neither the private historical inputs nor old experiment outputs can be
regenerated by checking out source. Keep the existing artifacts and local snapshots.
