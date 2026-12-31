set -eu
jw=$HOME/.codex/skills/jobwatch/jobwatch.py
python3 "$jw" start --job "$1" --project bitdraft --thread "$CODEX_THREAD_ID" --cmd "timeout -k 5 580 ../../../../.venv/bin/python -Bu bench.py $*" --cwd "$PWD" --log "$PWD/$1.log" --metric 'step=step=([0-9]+)' --milestone 'first@1m:step>=1' --done VERIFY_DONE --fail 'Traceback|out of memory' --deadline 10m --stall 90s --inbox-only
python3 "$jw" wait --job "bitdraft:$1"
