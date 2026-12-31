set -eu
D=artifacts/recovery/hunts/batch
JW=$HOME/.codex/skills/jobwatch/jobwatch.py
name=glimmer-batch-$1
limit=560
if [ "$1" = validate ]; then limit=300; fi
python3 "$JW" start --job "$name" --project bitdraft --thread "$CODEX_THREAD_ID" --group gpu --cmd "test \$(date +%H%M) -lt 1020 && timeout -k 8 $limit .venv/bin/python -Bu $D/run.py $1" --cwd "$PWD" --log "$D/$1.log" --stall 100s --deadline 10m --done BATCH_DONE --fail 'Traceback|out of memory' --inbox-only
python3 "$JW" wait --job bitdraft:$name
