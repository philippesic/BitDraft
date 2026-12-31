set -eu
D="$PWD/artifacts/recovery/hunts/batch-tiled"
JW="$HOME/.codex/skills/jobwatch/jobwatch.py"
name="bt-$1"
task=".venv/bin/python -Bu $D/run.py $1"
done_pattern=BATCH_DONE
if [ "$1" = confirm ]; then task="bash $D/confirm.sh"; done_pattern=CONFIRM_DONE; fi
test ! -f "$D/$1.log"
python3 -B "$D/quota.py"
python3 "$JW" start --job "$name" --project bitdraft --thread "$CODEX_THREAD_ID" --group gpu --cmd "export TMPDIR=$D CUDA_CACHE_PATH=$D/cache; timeout -k 5 $2 $task" --cwd "$PWD" --log "$D/$1.log" --stall 100s --deadline 20m --done "$done_pattern" --fail 'Traceback|out of memory|Quota handoff' --inbox-only
python3 "$JW" wait --job bitdraft:"$name"
