#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
echo '19ea860a74a2f084e1b4f3ef56a0f8da71d469833280a7308f8fd5424a740937  ui.tar.gz' | sha256sum -c -
if [[ ! -d ui-cache/dist ]]; then
    mkdir -p ui-cache/dist
    tar xzf ui.tar.gz -C ui-cache/dist
fi
if [[ ! -e src/ui/apps/chat/dist ]]; then
    ln -s "$PWD/ui-cache/dist" src/ui/apps/chat/dist
fi
test "$(realpath src/ui/apps/chat/dist)" = "$PWD/ui-cache/dist"
