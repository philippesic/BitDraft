set -euo pipefail
here=$PWD
for pair in "../../../qwen4/runtime-dc/src nvfp4-exact.patch" "../verify/src after-dc-tile.patch"; do
    read -r base patchfile <<< "$pair"
    mkdir -p checksrc/ggml/src/ggml-cuda
    cp "$base"/ggml/src/ggml-cuda/{decode-consistent.cuh,ggml-cuda.cu,mm.cu} checksrc/ggml/src/ggml-cuda/
    (cd checksrc && GIT_CEILING_DIRECTORIES="$here" git apply --check "../$patchfile" && GIT_CEILING_DIRECTORIES="$here" git apply "../$patchfile")
    cmp src/ggml/src/ggml-cuda/ggml-cuda.cu checksrc/ggml/src/ggml-cuda/ggml-cuda.cu
    cmp src/ggml/src/ggml-cuda/decode-consistent.cuh checksrc/ggml/src/ggml-cuda/decode-consistent.cuh
    if [ "$patchfile" = nvfp4-exact.patch ]; then
        cmp src/ggml/src/ggml-cuda/mm.cu checksrc/ggml/src/ggml-cuda/mm.cu
    else
        diff -u src/ggml/src/ggml-cuda/mm.cu checksrc/ggml/src/ggml-cuda/mm.cu > checksrc/tile.diff || test $? -eq 1
        grep '^@@' checksrc/tile.diff
    fi
    echo "$patchfile OK"
done
