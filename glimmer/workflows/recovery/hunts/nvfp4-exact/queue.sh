set -eu
jw=$HOME/.codex/skills/jobwatch/jobwatch.py
python3 "$jw" start --job "$1" --project bitdraft --group gpu --thread "$CODEX_THREAD_ID" --cmd "timeout -k 5s ${3}s python3 -u run.py $1 $2" --cwd "$PWD" --log "$PWD/$1.log" --metric 'step=step=([0-9]+)' --milestone 'first@75s:step>=1' --done PILOT_FINISHED --fail 'Traceback|out of memory' --deadline 6h --stall 90s --inbox-only
python3 "$jw" wait --job "bitdraft:$1"
