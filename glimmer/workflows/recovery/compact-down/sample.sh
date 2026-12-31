set -eu
umask 077
pid=$(pgrep -f '^../../../.venv/bin/python -Bu panel.py run panel01' | head -1)
test -n "$pid"
test "$(readlink /proc/$pid/cwd)" = "$PWD"
cg=/sys/fs/cgroup$(cut -d: -f3- "/proc/$pid/cgroup")
{ date; echo "$cg"; cat "$cg/memory.events"; head -18 "$cg/memory.stat"; cat "$cg/memory.swap.max" "$cg/memory.max"; grep Cpus_allowed_list /proc/$pid/status; } | tee "$1"
