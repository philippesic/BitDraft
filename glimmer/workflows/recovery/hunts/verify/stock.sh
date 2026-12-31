set -eu
export CUDA_VISIBLE_DEVICES="" TMPDIR=$PWD
cd stock
ninja -t commands ggml-cuda | grep '/mm.cu.o ' |sed "s|/home/philip/BitDraft/artifacts/qwen4/runtime-dc|$PWD/..|g" > compile.sh
bash -e compile.sh
