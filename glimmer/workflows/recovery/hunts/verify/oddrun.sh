set -euo pipefail
bash oddmicro.sh "$1-native" | sed 's/VERIFY_DONE/NATIVE_COMPLETE/'
../../../../.venv/bin/python -Bu oddbench.py "$@"
