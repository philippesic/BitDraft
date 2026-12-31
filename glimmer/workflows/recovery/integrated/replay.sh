#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
base=43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100
src="${1:-src}"
if [[ ! -e "$src" ]]; then
    git clone --quiet --no-local --no-checkout ../native/src "$src"
    git -C "$src" checkout --quiet --detach "$base"
    git -C "$src" apply --index "$root/combined.patch"
fi
cd "$src"
test "$(git rev-parse HEAD)" = "$base"
idx=$(mktemp -d "$root/replay.XXXXXX")
trap 'rm -f "$idx/index"; rmdir "$idx"' EXIT
export GIT_INDEX_FILE=$idx/index
git read-tree HEAD
for patch in "$root/../native/w1a8-dflash2-43f93ee.patch" "$root/../../qwen4/runtime-dc/decode-consistent-complete.patch" "$root/../hunts/verify/dc-tile.patch" "$root/dc-w1ax-only.patch"; do
    git apply --cached --check "$patch"
    git apply --cached "$patch"
    echo "$(git write-tree) $(basename "$patch")"
done
tree=$(git write-tree)
git read-tree HEAD
git apply --cached --check "$root/combined.patch"
git apply --cached "$root/combined.patch"
git diff --cached --check HEAD
test "$(git write-tree)" = "$tree"
git diff --exit-code --quiet
echo "$tree combined.patch and working sources match"
