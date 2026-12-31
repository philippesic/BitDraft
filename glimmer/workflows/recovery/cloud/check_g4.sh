#!/usr/bin/env bash
set -eu -o pipefail

export COLAB_CLI_ASSIGN_RETRIES=0
export BROWSER=/bin/false

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG="${COLAB_PROBE_CONFIG:-$SCRIPT_DIR/colab-probe-session.json}"
session="bitdraft-glimmer-g4-probe-$(date -u +%Y%m%d%H%M%S)"

colab_adc() { colab --auth=adc --config "$CFG" "$@" </dev/null; }
audit() {
    colab_adc sessions
    colab_adc usage
}

echo "=== START UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
colab version
account=$(audit 2>&1)
printf '%s\n' "$account"
if ! grep -qx 'Active assignments: 0' <<<"$account" || ! grep -q 'No active sessions found on server' <<<"$account"; then
    echo "ABORT: Colab account is not idle (refusing to allocate alongside existing assignment)." >&2
    exit 2
fi

allocated=no
release() {
    status=$?
    trap - EXIT
    echo "=== RELEASE START UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) (exit=$status) ==="
    if [[ "$allocated" = yes ]]; then
        colab_adc stop --session "$session" || status=3
    fi
    audit || status=4
    echo "=== END UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    exit "$status"
}
trap release EXIT

echo "=== ALLOCATING G4 SESSION: $session ==="
colab_adc new --session "$session" --gpu G4
allocated=yes

echo "=== ACTIVE USAGE (LIVE G4 RATE) ==="
colab_adc usage

echo "=== REMOTE HARDWARE & DEPENDENCY PROBE ==="
colab_adc exec --timeout 90 --session "$session" <<'PY'
import importlib, os, platform, shutil, subprocess, sys

def cmd(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return f"ERR: {e}"

print("OS:", platform.platform(), "Python:", sys.version.replace("\n", " "))
print("CPU count:", os.cpu_count())
print("GPU:", cmd("nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version", "--format=csv"))
print("NVCC:", cmd("nvcc", "--version"))
codes = cmd("nvcc", "--list-gpu-code").split()
print("NVCC sm_120:", "sm_120" in codes, "compute_120:", "compute_120" in codes, "sm_120a:", "sm_120a" in codes)
print("MEM_MB:", cmd("free", "-m"))
print("DISK_CONTENT:", shutil.disk_usage("/content"))
print("DISK_TMP:", shutil.disk_usage("/tmp"))
print("DRIVE_PATH_EXISTS:", os.path.exists("/content/drive"))
tools = ["cmake", "ninja", "git", "curl", "g++", "gcc", "zstd", "rsync", "gcloud", "gsutil", "uv"]
for t in tools:
    p = shutil.which(t)
    ver = ""
    if p and t in ("cmake", "ninja", "git", "g++", "zstd", "gcloud", "uv"):
        ver = cmd(t, "--version").splitlines()[0]
    print(f"TOOL {t}: {p or 'MISSING'} {ver}")
for pkg in ("torch", "numpy", "gguf", "safetensors", "transformers", "huggingface_hub", "pyarrow", "accelerate", "modelopt"):
    try:
        m = importlib.import_module(pkg)
        extra = ""
        if pkg == "torch":
            has_fp32 = hasattr(m.backends.cuda.matmul, "fp32_precision")
            extra = f" cuda={m.version.cuda} avail={m.cuda.is_available()} cap={m.cuda.get_device_capability(0) if m.cuda.is_available() else None} fp32_precision_attr={has_fp32}"
        print(f"PKG {pkg}: {getattr(m, '__version__', 'installed')}{extra}")
    except Exception as e:
        print(f"PKG {pkg}: MISSING ({type(e).__name__}: {e})")
PY

echo "=== PRE-RELEASE USAGE ==="
colab_adc usage
