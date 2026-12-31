set -eu
export CUDA_VISIBLE_DEVICES="" TMPDIR=$PWD
cd fuse
ninja -t commands ggml-cuda | grep -E '/(fusion|ggml-cuda).cu.o ' |sed "s|/home/philip/BitDraft/artifacts/qwen4/runtime-dc|$PWD/..|g" > compile.sh
bash -e compile.sh
