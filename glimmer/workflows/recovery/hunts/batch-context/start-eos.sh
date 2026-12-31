set -eu
D="$PWD/artifacts/recovery/hunts/batch-context"
JW="$HOME/.codex/skills/jobwatch/jobwatch.py"
name="bctx-$1"
test ! -f "$D/$1.log"
sha256sum --check "$D/../batch-tiled/hashes"
python3 -B "$D/quota.py"
python3 "$JW" start --job "$name" --project bitdraft --thread "$CODEX_THREAD_ID" --group gpu --cmd "export TMPDIR=$D CUDA_CACHE_PATH=$D/cache; timeout -k 4 $2 .venv/bin/python -Bu $D/eos.py $1" --cwd "$PWD" --log "$D/$1.log" --stall 130s --deadline 52m --done 'BATCH_DONE' --fail 'Traceback|out of memory|Quota handoff' --inbox-only
python3 "$JW" wait --job bitdraft:"$name"
