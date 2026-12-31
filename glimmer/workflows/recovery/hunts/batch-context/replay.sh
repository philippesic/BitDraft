set -eu
D="$PWD/artifacts/recovery/hunts/batch-context"
sha256sum --check "$D/hashes"
sha256sum --check "$D/models.sha256"
sha256sum --check "$D/../batch-tiled/hashes"
R=$(mktemp -d "$D/replay-XXXXXXXX")
mkdir "$R/cache"
cp "$D/quota.py" "$R/"
for script in run.py eos.py audit.py; do
    sed -e 's@^libs = base.parent /@libs = base.parent.parent /@' \
        -e 's@base.parents\[2\]@base.parents[3]@' \
        -e 's@^            base.parent$@            base.parent.parent@' \
        -e 's@prior = base.parent /@prior = base.parent.parent /@' "$D/$script" > "$R/$script"
done
for script in start.sh start-eos.sh; do
    sed -e "s@^D=.*@D=\"$R\"@" -e "s@^name=.*@name=\"bctx-${R##*/}-\$1\"@" \
        -e 's@/../batch-tiled/@/../../batch-tiled/@' "$D/$script" > "$R/$script"
done
echo "$R"
if [ "${1:-}" = prepare ]; then exit 0; fi
test "${1:-}" = run
for pair in "start.sh long 200" "start-eos.sh eos 140" "start.sh reverse 80" "start-eos.sh eos2 240"; do
    set -- $pair
    bash "$R/$1" "$2" "$3"
    grep -q '^BATCH_DONE' "$R/$2.log"
done
python3 -B "$R/audit.py" long reverse eos eos2
python3 "$HOME/.codex/skills/jobwatch/jobwatch.py" done-check --thread "$CODEX_THREAD_ID" --repo "$PWD"
