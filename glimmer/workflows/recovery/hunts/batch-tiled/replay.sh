set -eu
D="$PWD/artifacts/recovery/hunts/batch-tiled"
R="$D/replay-$(date +%Y%m%d-%H%M%S)"
mkdir "$R" "$R/cache"
cp "$D"/{audit.py,quota.py} "$R/"
cp "$D/libggml-cuda.so.1" "$D/nonunified.so" "$R/"
sed "s|^D=.*|D=$R|;s|name=\"bt-|name=\"bt-$(date +%H%M%S)-|" "$D/start.sh" > "$R/start.sh"
sed "s|^D=.*|D=$R|" "$D/confirm.sh" > "$R/confirm.sh"
sed 's/^            base.parent$/            base.parent.parent/' "$D/run.py" > "$R/run.py"
echo "$R"
python3 -B "$R/quota.py"
sha256sum --check "$D/hashes"
if [ "${1:-}" = --prepare-only ]; then exit 0; fi
bash "$R/start.sh" screen 255
grep '^BATCH_DONE' "$R/screen.log"
python3 -B "$R/audit.py" screen
bash "$R/start.sh" confirm 390
grep '^CONFIRM_DONE' "$R/confirm.log"
python3 -B "$R/audit.py" screen repeat near witness > "$R/audit.txt"
cat "$R/audit.txt"
