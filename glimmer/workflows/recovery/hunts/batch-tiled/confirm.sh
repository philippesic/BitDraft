set -eu
D="$PWD/artifacts/recovery/hunts/batch-tiled"
for panel in repeat near witness; do
    python3 -B "$D/quota.py"
    .venv/bin/python -Bu "$D/run.py" "$panel"
    python3 -B "$D/audit.py" screen "$panel" > "$D/$panel-audit.txt"
    if grep '^CHECK' "$D/$panel-audit.txt"; then exit 1; fi
done
echo CONFIRM_DONE
