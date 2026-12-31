set -euo pipefail
bash stockmicro.sh "$1-native" | sed 's/VERIFY_DONE/NATIVE_COMPLETE/'
../../../../.venv/bin/python -Bu bench.py "$@"
