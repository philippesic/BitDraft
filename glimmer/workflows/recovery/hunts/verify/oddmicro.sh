set -eu
export GGML_CUDA_DECODE_CONSISTENT=32 GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV=8
export LD_LIBRARY_PATH=$PWD/odd/bin
for t in 4 5; do
    export GGML_CUDA_DC_TILE=4 GGML_CUDA_DC_TAIL=$((t-4)) LOGIT_DIR=$PWD/$1/$t
    mkdir -p "$LOGIT_DIR"
    ./bench ../../../glimmer-pilot/Muse*IQ3_XXS.gguf --prefills 512 --widths 1,4,5,7,11 --fa on --repeats 8 > "$LOGIT_DIR/time" 2>"$LOGIT_DIR/log"
    grep -A6 '^# SUMMARY' "$LOGIT_DIR/time"
    for w in 1 4 5 7 11; do
        cmp "$1/4/$w" "$1/$t/$w" || echo "DRIFT tile=$t width=$w"
    done
    echo step=$t
done
echo VERIFY_DONE
