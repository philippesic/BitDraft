# Glimmer workflow catalog

Use [the development guide](../docs/glimmer.md) for new work. Edit the
[Python package](../bitdraft/glimmer/cli.py) and [native driver](../native/glimmer/runtime).
This directory preserves the independently runnable source versions used
in the original measurements. Their filenames, import paths and bytes enter
experiment receipts. Some are diagnostic variants, including rejected ones.

`python -m bitdraft glimmer stage` verifies [the catalog](workflows.sha256)
and copies missing files from `workflows/` into the matching paths under
`artifacts/`. It refuses conflicting files and symlinks before copying.
It never launches jobs or restores weights. Do not execute the originals
in place. Some write relative to their own file location. Historical queue
scripts assume the 5080 host, jobwatch and systemd. Some reconstruction
scripts use the original absolute checkout path or require old receipts.
Read them before use. The [original lock](overnight.lock) and [project](overnight.toml)
preserve the dependency identity against which the CUDA controls were recorded.

| Workflow | Entry points under workflows |
| --- | --- |
| Models and development targets | [Official](workflows/glimmer-production/fetch_and_verify.py), [IQ3](workflows/glimmer-pilot/fetch.py), [NVFP4 GGUF](workflows/recovery/local-nvfp4/download_target.py) |
| Bank and isolation | [Restore sources](workflows/recovery/bank/restore_sources.py), [assemble](workflows/recovery/bank/build_provisional_clean_bank.py), [audit](workflows/recovery/screen-audit/audit.py), [tokenize](workflows/recovery/screen-tokenize/bridge.py), [agentic overlap](workflows/recovery/agentic-audit/census.py) |
| Official NVFP4 | [Dependency pins](workflows/recovery/official-run/deps.lock), [accelerator](workflows/recovery/official-speed/accelerate_nv.py), [writer](workflows/recovery/fast-writer/main.py), [packed capture](workflows/recovery/live-packed/live.py) |
| Training | [Packed CUDA](workflows/recovery/packed-cuda/bridge.py), [frozen signs](workflows/recovery/frozen-sign/control.py), [restart and export](workflows/recovery/frozen-roundtrip/roundtrip.py) |
| Quantization | [Control](workflows/recovery/compression/control.py), [compact](workflows/recovery/compact/compact.py), [raw draft scores](workflows/recovery/raw-head/derive.py), [mixed precision](workflows/recovery/compact-down/mix.py) |
| Native optimization | [Verifier](workflows/recovery/hunts/verify/dc-tile.patch), [batch](workflows/recovery/hunts/batch-tiled/batch-tiled.patch), [rollback](workflows/recovery/hunts/nvfp4-exact/nvfp4-exact.patch), [benchmark](workflows/recovery/integrated/bench.py) |
| Qualification | [Candidate replay](workflows/recovery/candidate-replay/replay.py), [selector](workflows/recovery/selector-fast/fast.cpp), [feature masks](workflows/recovery/tap-joint/measure.py), [local NVFP4](workflows/recovery/nvfp4-down/panel.py) |
| Research | [Batch crossover](workflows/whiteboard/glimmer-research/batch-crossover.html), [first miss](workflows/whiteboard/glimmer-research/first-miss.html), [features](workflows/whiteboard/glimmer-research/taps.html), [selector](workflows/whiteboard/glimmer-research/selector.html) |

The [llama.cpp MIT license](llama.cpp.LICENSE) covers derived native sources.
The [upstream license](workflows/recovery/acceptance/upstream.LICENSE) accompanies
the Z Lab reference. The unmodified [chat template](../bitdraft/glimmer/data/glimmer_chat_template.jinja)
comes from [Meta's official NVFP4 revision](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604)
under Apache-2.0.
