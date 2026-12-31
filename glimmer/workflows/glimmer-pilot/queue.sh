set -eu
jw=${JW:-$HOME/.gemini/config/skills/jobwatch/jobwatch.py}
[ -f "$jw" ] || jw=$HOME/.codex/skills/jobwatch/jobwatch.py
thread=${CODEX_THREAD_ID:-${ANTIGRAVITY_CONVERSATION_ID:-${T3CODE_THREAD_ID:-glimmer-pilot}}}
python3 "$jw" start --project bitdraft --job "$1" --thread "$thread" --cmd "$2" --cwd "$PWD" --log "$PWD/$1.log" --done "$3" --deadline 18m --stall 6m --inbox-only
python3 "$jw" wait --job "bitdraft:$1" --timeout 8m
