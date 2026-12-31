set -eu
d=$(mktemp -d)
cp board.json index.html "$d/"
sed s/7313/17314/g board.py > "$d/board.py"
sed s/7313/17314/g smoke.cjs > "$d/smoke.cjs"
python3 "$d/board.py" &
pid=$!
trap 'kill "$pid"' EXIT
sleep .3
node "$d/smoke.cjs" "$HOME"/.t3/runtime/versions/*7045/node_modules/playwright-core "$HOME"/.t3/tools/chrome-headless-shell/linux64/159*/chrome-headless-shell
