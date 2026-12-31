set -eu
cd "$(dirname "$0")"
python3 -B verify.py
node smoke.cjs "$HOME"/.t3/runtime/versions/*7045/node_modules/playwright-core "$HOME"/.t3/tools/chrome-headless-shell/linux64/159*/chrome-headless-shell
