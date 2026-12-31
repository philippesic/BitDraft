set -eu
export GGML_CUDA_DECODE_CONSISTENT=32 GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV=8 GGML_CUDA_DC_TILE=4
export LD_LIBRARY_PATH=$PWD/fuse/bin
for t in 0 1 2 3; do
    export GGML_CUDA_DC_SAFE=$((t==1 || t==2)) LOGIT_DIR=$PWD/$1/$t
    mkdir -p "$LOGIT_DIR"
    ./bench ../../../glimmer-pilot/Muse*IQ3_XXS.gguf --prefills 512 --widths 1,2,3,4,8 --fa on --repeats 16 > "$LOGIT_DIR/time" 2>"$LOGIT_DIR/log"
    grep -A6 '^# SUMMARY' "$LOGIT_DIR/time"
    for w in 1 2 3 4 8; do
        cmp "$1/0/$w" "$1/$t/$w" || echo "DRIFT tile=$t width=$w"
    done
    echo step=$((t+1))
done
echo VERIFY_DONE
