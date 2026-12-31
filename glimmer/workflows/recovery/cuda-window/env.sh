set -euo pipefail
umask 077
ulimit -c 0
D=$PWD
R=$(realpath ..)
L=$R/integrated/build/bin
S=$R/integrated/src
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export XDG_CACHE_HOME=$D/cache TMPDIR=$D HF_HOME=$D/hf TRITON_CACHE_DIR=$D/triton CUDA_CACHE_PATH=$D/cuda HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export LLAMA_DFLASH_DEV=1 GGML_CUDA_DECODE_CONSISTENT=32 GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV=8 GGML_CUDA_DC_TILE=4 GGML_CUDA_DC_W1AX_FUSION=0 BITDRAFT_PACK_W1WIDE=0 BITDRAFT_PACK_TRACE=1 LD_LIBRARY_PATH=$L:${LD_LIBRARY_PATH:-}
O=$R/official-run
export PYTHONPATH=$R/reviewed-projection:$R/reviewed-input:$R/fast-writer:$R/projection-screen:$R/acceptance:$R/fusion-binding:$R/train-input:$O:$O/deps:$R/writer:$R/../..:$R/screen-tokenize:$R/screen-audit:$R/bank:$R
