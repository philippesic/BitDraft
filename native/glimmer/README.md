# Glimmer native runtime

The [runtime driver](runtime) builds the server and probes from
[llama.cpp at 43f93ee8](https://github.com/ggml-org/llama.cpp/commit/43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100).
The upstream [MIT license](LICENSE.llama.cpp) applies to upstream code.
The driver fetches that commit into a new directory, applies the tracked
patches and checks the resulting Git tree against a pinned ID. A local
source repository may contain unrelated changes. Only the pinned commit
is read, and its worktree is left untouched.

## Source check and build

Run from the BitDraft root. Git and Bash on Linux are enough to verify
all six source trees. Without the optional final source argument the
driver fetches the commit from GitHub. For an offline build set
`LLAMA_REPO` to an existing llama.cpp repository containing the commit,
such as `$PWD/artifacts/qwen4/runtime/src` on the development host.

```sh
native/glimmer/runtime verify "${LLAMA_REPO:-}"
mkdir -p artifacts/glimmer
native/glimmer/runtime build nvfp4 artifacts/glimmer/nvfp4 "${LLAMA_REPO:-}"
```

Use a fresh output directory for each build. Replace `build` with
`prepare` to stop after checking out the patched source in `OUTPUT/src`.
The build needs CMake, Ninja, a C++17 compiler, and the CUDA toolkit.
Defaults are `JOBS=4` and `CUDA_ARCHITECTURES=120` for the RTX 5080.
CUDA 13.1 with GCC 15 was used locally. The server is headless. UI
downloads are disabled. The build writes shared libraries and
`llama-server` to `OUTPUT/build/bin` and native probes to `OUTPUT/helpers`.
The compiler and build path can change the binary hashes.

| Profile | Patch order | Purpose |
| --- | --- | --- |
| `integrated` | integrated | W1A4/A8, DFlash 2, consistent decoding, four-column tiling and optional W1Ax fusion. Original selector replay control. |
| `down` | integrated, down | Also accepts the five-layer Q4_K final down, up/down and whole final FFN variants. Keeps the dense and W1 paths. |
| `nvfp4` | integrated, down, after-dc-tile, live-counters | Adds guarded exact scaled NVFP4 verification and live dispatch counters. Use for the local Q8-embedding NVFP4 target. |
| `nvfp4-kv` | nvfp4 profile plus quant-kv-dc | Applies the single-sequence vector attention and fixed split rules to 128-wide heads with equal Q4_0 or Q8_0 K and V. |
| `exact` | dc, nvfp4-exact | Standalone scaled NVFP4 control, without tiling or W1Ax. |
| `batch` | dc, batch-tiled | Standalone Q4_K drafter and IQ3 batch control. For the measured isolated-prompt and multi-sequence vector attention path set both `GLIMMER_ISOLATE=1` and `GLIMMER_MULTI=1`. Unset them to disable. |

The integrated patch includes the BitDraft W1Ax port, decode consistency
changes, MMVQ tiling and opt-in W1Ax fusion. The mixed loader and live
NVFP4 changes originally used separate shared-library overrides. This
build applies their source changes together. Do not preload old libraries
when testing a new build. Source tree checks alone do not qualify a new
binary for timing or model parity.

## Native checks

To recompile only the probes against a prepared, matching runtime, use
a new output directory. The helper command checks the source tree.
Supply libraries built from that same tree.

```sh
out=$PWD/artifacts/glimmer/nvfp4
native/glimmer/runtime helpers nvfp4 "$out/src" "$out/build" "$out/extra-helpers"
CUDA_VISIBLE_DEVICES='' "$out/helpers/test_w1ax_ops" --backend cpu
CUDA_VISIBLE_DEVICES='' "$out/helpers/test_dflash2_native" --check-load "$DRAFT_GGUF" --ngl 0
```

All profiles build `bench` (verification width benchmark), `exact`
(rollback and logit checks) and `glimmer_capture` (GGUF capture helper).
The four W1Ax profiles also build the operator and model tests above,
`resident` for CPU parity and `replay` and `fast` for CUDA selector
comparisons. Those replay helpers take binary inputs from their matching
drivers. The fast selector instrumentation expects the original all-W1A8
layout. Keep the matched source, exported GGUF and settings together.
The IQ3 filename guard in the capture helper is only a first check.
Use pinned Unsloth NVFP4 captures for development supervision. Keep IQ3 development-only.

## Local server settings

For the short batch-one depth-three local NVFP4 comparison, export the
target and drafter GGUF paths and use the following command in the
serialized GPU job. The input embedding stays on CPU with this local
Q8-embedding target. The selector tables are explicitly CPU mapped.
This is a tight fit on a 16 GiB card. Verify device placement and memory
before enlarging the context.

```sh
out=$PWD/artifacts/glimmer/nvfp4
export LD_LIBRARY_PATH="$out/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_CUDA_DECODE_CONSISTENT=32 GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV=8
export GGML_CUDA_DC_TILE=4 GGML_CUDA_DC_W1AX_FUSION=0 BITDRAFT_PACK_W1WIDE=0
export OMP_NUM_THREADS=1 GGML_CUDA_NVFP4_EXACT=0
"$out/build/bin/llama-server" -m "$TARGET_GGUF" -ngl 99 --fit off \
    -np 1 -c 512 -b 64 -ub 64 -fa on -t 3 -tb 3 -td 3 -tbd 3 --threads-http 2 \
    --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-webui --no-warmup \
    --host 127.0.0.1 --metrics --jinja --spec-type draft-dflash -md "$DRAFT_GGUF" \
    -ngld 99 --spec-draft-n-max 3 -otd 'selector_(predecessor|successor)\.weight=CPU'
```

Compare against the same prefill and attention settings with
`--spec-type none` and the draft arguments removed. Check complete
response token IDs and stop reasons before accepting timings. Depth 3
uses four slots. For the guarded depth 5 test use six slots and set
`GGML_CUDA_NVFP4_EXACT=1` on the NVFP4 profile. The opt-in kernel
targets widths 5–32 for a single sequence with full-position verifier
outputs and last-row-only prefill. Check dispatch counters. A short
all-output prefill can look like verification. Do not assume exactness
under other schedules, across different targets or after changing Flash
Attention. Keep the official NVFP4 target and this local GGUF distinct.

## RTX 5080 at 2048 context

For the local NVFP4 GGUF keep all target blocks and the output head on
GPU. Start with the command above and change to `-c 2048 -t 8 -tb 8 -td 8 -tbd 8`.
Use **one** of these replacements for `-ngld` and `-otd` at depth 3.

```sh
# W1A8 with Q4_K final down projection
-ngld 99 -otd 'selector_(predecessor|successor)\.weight=CPU,^fc\.weight=CPU,^blk\.4\.ffn_down\.weight=CPU,^blk\.[0-2]\.attn_(q|k|v|output)\.weight=CPU'
# Matched Q4_K DFlash 2
-ngld 2 -otd 'selector_(predecessor|successor)\.weight=CPU'
```

The first recipe leaves 512.92 MiB of assistant weights on CUDA. The
second leaves 415.09 MiB, with four draft blocks in RAM. Check actual
buffer sizes, available VRAM during long prefill, and exact target-only
responses. The target-only control omits all assistant flags as above.
The [local measurements](../../results/local-qualification/glimmer-1231.md)
used the retained NVFP4 live server with the compact-down loader. Recheck
after a rebuild. Timing the two placements measures fit on this device.

## Filled contexts on the RTX 5080

Build the `nvfp4-kv` profile as above. Run these commands from the repo
root in a watched GPU job with the local target, both assistant exports
and pilot prompt IDs available. The serving probe reuses the pinned
request and monitoring helpers. It starts one server per case, guards
128 MiB of free VRAM and writes raw evidence to a new run directory in
`artifacts/glimmer/serving`. Put each matching target before the drafts.

```sh
out=artifacts/glimmer/nvfp4-kv
.venv/bin/python -Bu native/glimmer/probes/serving.py --bin "$out/build/bin" \
    screen32 target-32-q4_0-gpu down-32-q4_0-gpu matched-32-q4_0-gpu
.venv/bin/python -B native/glimmer/probes/serving.py --audit \
    screen32 down-32-q4_0-gpu matched-32-q4_0-gpu

GGML_CUDA_DECODE_CONSISTENT=32 GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV=8 \
GGML_CUDA_DC_TILE=4 GGML_CUDA_NVFP4_EXACT=1 OMP_NUM_THREADS=1 \
"$out/helpers/bench" "$TARGET_GGUF" --ctx 32768 --batch 64 \
    --prefills 512,7936,32512 --widths 1,2,4,6,8 --repeats 8 --warmup 2 \
    --threads 8 --fa on --swa-full 0 --kv q4_0 --check-serial
```

Case names encode placement recipe, context in Ki tokens (8, 16, 32),
target K and V type (`q4_0`, `q8_0`, `f16`) and GPU or CPU attention
(`gpu` or `cpu`). Use `--answer 512` for the longer code request. The
audit compares prompt, tokens, text and stops against the matching target.
With `--export FILE.gguf`, the `custom` case uses the hybrid placement.
Substitute `gpu_fc`, `gpu_attn` or `gpu_down` for `custom` to move just the
fusion matrix, first three attention blocks or last down matrix onto the
GPU. `gpu_fc_attn` moves fusion and attention together. `gpu_body` leaves
only the two selector tables on CPU. `matched3` loads one more matched
block on GPU. Confirm CUDA model bytes in the log before interpreting
any delta. These are explicit placement probes. Check the memory budget
for each export, context and device before running a case.
Inspect retrieval and dispatch counters separately. The bench compares
each verifier row with its serial logits outside the timed region.

The December screen used the retained live server, an incremental rebuild
of CUDA attention and `--loader artifacts/recovery/compact-down/lib`.
Omit that override for a fresh build. The new profile's source tree
was verified. Repeat the checks when using a freshly linked server.
