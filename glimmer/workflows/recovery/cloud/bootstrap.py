#!/usr/bin/env python3
"""Glimmer 1.5 30B NVFP4 cloud bootstrap script (adapted from archived qwen4/cloud/bootstrap.py).

Stages verified public runtime sources and pinned NVFP4 weights on cloud GPU hosts
(Colab G4 or GCP Spot g4-standard-48) without uploading private data or secrets.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ALLOWED_SCHEMA = "bitdraft-glimmer-cloud-pins-v1"
ALLOWED_RUNTIME_URL = "https://github.com/ggml-org/llama.cpp.git"
ALLOWED_EXTENSIONS = (".gguf", ".safetensors")
FORBIDDEN_TRAINING_QUANTS = ("iq2", "iq3", "iq4")

GPU_PROFILES = {
    "g4": {
        "name_substr": "RTX PRO 6000",
        "min_cap": "12.0",
        "min_total_mib": 90000,
        "min_free_mib": 64000,
        "cuda_arch": "120",
    },
    "local-5080": {
        "name_substr": "RTX 5080",
        "min_cap": "12.0",
        "min_total_mib": 15000,
        "min_free_mib": 10000,
        "cuda_arch": "120",
    },
}


def require(cond: bool, reason: str) -> None:
    if not cond:
        raise SystemExit(reason)


def read(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def run(*args: str | Path) -> None:
    subprocess.run([str(a) for a in args], check=True)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def local_filename(entry: dict) -> str:
    return str(entry.get("local_name") or Path(entry["name"]).name)


def validate(p: dict) -> None:
    require(p.get("schema") == ALLOWED_SCHEMA, f"invalid schema: expected {ALLOWED_SCHEMA}")
    require(p.get("runtime_url") == ALLOWED_RUNTIME_URL, "invalid runtime source")
    require(
        re.fullmatch("[a-f0-9]{40}", str(p.get("runtime_commit", ""))) is not None,
        "immutable runtime_commit required",
    )
    precision = str(p.get("precision", "")).upper()
    require(precision == "NVFP4", f"Glimmer cloud bootstrap requires precision=NVFP4 (got {precision!r})")
    require(re.fullmatch(r"[\w-]+/[\w.-]+", str(p.get("repo", ""))) is not None, "invalid default repo")
    require(
        re.fullmatch("[a-f0-9]{40}", str(p.get("revision", ""))) is not None,
        "immutable default revision required",
    )
    files = p.get("files")
    require(isinstance(files, list) and len(files) > 0, "empty model manifest")
    seen_names: set[str] = set()
    for entry in files:
        repo = str(entry.get("repo", p["repo"]))
        rev = str(entry.get("revision", p["revision"]))
        require(re.fullmatch(r"[\w-]+/[\w.-]+", repo) is not None, f"invalid entry repo: {repo!r}")
        require(re.fullmatch("[a-f0-9]{40}", rev) is not None, f"immutable entry revision required: {rev!r}")
        name = str(entry.get("name", ""))
        require(
            any(name.endswith(ext) for ext in ALLOWED_EXTENSIONS)
            and re.fullmatch(r"[\w./-]+", name) is not None
            and ".." not in name.split("/")
            and not name.startswith("/"),
            f"invalid artifact path: {name!r}",
        )
        lower_name = name.lower()
        for bad in FORBIDDEN_TRAINING_QUANTS:
            require(
                bad not in lower_name,
                f"refusing development-only quant {bad!r} in NVFP4 cloud manifest: {name!r}",
            )
        out_name = local_filename(entry)
        require(
            "/" not in out_name and "\\" not in out_name and out_name not in ("", ".", ".."),
            f"invalid local_name: {out_name!r}",
        )
        require(out_name not in seen_names, f"duplicate local artifact name: {out_name!r}")
        seen_names.add(out_name)
        require(
            re.fullmatch("[a-f0-9]{64}", str(entry.get("sha256", ""))) is not None
            and isinstance(entry.get("size"), int)
            and entry["size"] > 0,
            f"invalid digest or size for {name!r}",
        )


def check_runtime_deps() -> dict[str, object]:
    tools = {}
    for tool in ["cmake", "ninja", "git", "curl", "g++", "zstd", "gcloud"]:
        tools[tool] = shutil.which(tool) or "MISSING"
    packages = {}
    for pkg in ("torch", "numpy", "gguf", "pyarrow", "safetensors", "huggingface_hub"):
        try:
            mod = importlib.import_module(pkg)
            info: dict[str, object] = {"version": getattr(mod, "__version__", "installed")}
            if pkg == "torch":
                info["cuda"] = mod.version.cuda
                info["cuda_available"] = bool(mod.cuda.is_available())
                info["fp32_precision_attr"] = hasattr(mod.backends.cuda.matmul, "fp32_precision")
            packages[pkg] = info
        except Exception as exc:
            packages[pkg] = {"missing": f"{type(exc).__name__}: {exc}"}
    return {
        "python": sys.version.split()[0],
        "tools": tools,
        "packages": packages,
    }


def preflight(root: Path, p: dict, *, gpu_profile: str, feature_scratch_gib: int) -> None:
    prof = GPU_PROFILES[gpu_profile]
    gpu = read(
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    )
    print("gpu:", gpu, flush=True)
    require(len(gpu.splitlines()) == 1, f"expected one GPU for profile {gpu_profile}")
    name, total, free, cap, driver = [x.strip() for x in gpu.split(",")]
    require(
        prof["name_substr"] in name
        and cap == prof["min_cap"]
        and int(total) >= int(prof["min_total_mib"])
        and int(free) >= int(prof["min_free_mib"]),
        f"GPU mismatch for profile {gpu_profile}: {gpu}",
    )
    nvcc_codes = read("nvcc", "--list-gpu-code").split()
    require(
        f"sm_{prof['cuda_arch']}" in nvcc_codes or f"compute_{prof['cuda_arch']}" in nvcc_codes,
        f"need CUDA compiler with sm_{prof['cuda_arch']} support",
    )
    print(read("nvcc", "--version"), flush=True)
    deps = check_runtime_deps()
    print("deps:", json.dumps(deps, sort_keys=True), flush=True)
    for tool in ("cmake", "ninja", "git", "curl", "g++"):
        require(deps["tools"][tool] != "MISSING", f"missing required build tool: {tool}")
    remaining_model_bytes = sum(
        entry["size"] for entry in p["files"] if not (root / local_filename(entry)).exists()
    )
    required = (20 + feature_scratch_gib) * (1024**3) + remaining_model_bytes
    available = shutil.disk_usage(root).free
    print(
        json.dumps(
            {
                "required_bytes": required,
                "remaining_model_bytes": remaining_model_bytes,
                "feature_scratch_gib": feature_scratch_gib,
                "free_bytes": available,
                "gpu_profile": gpu_profile,
                "driver": driver,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    require(available >= required, f"insufficient scratch space: {available} < {required}")


def build_runtime(root: Path, p: dict, *, gpu_profile: str, parallel: int) -> None:
    prof = GPU_PROFILES[gpu_profile]
    src = root / "src"
    build = root / "build"
    if not src.exists():
        run("git", "init", src)
        run("git", "-C", src, "remote", "add", "origin", p["runtime_url"])
    require(
        read("git", "-C", str(src), "remote", "get-url", "origin") == p["runtime_url"],
        "source origin mismatch",
    )
    require(not read("git", "-C", str(src), "status", "--porcelain"), "dirty source tree")
    run("git", "-C", src, "fetch", "--depth=1", "origin", p["runtime_commit"])
    run("git", "-C", src, "checkout", "--detach", p["runtime_commit"])
    require(read("git", "-C", str(src), "rev-parse", "HEAD") == p["runtime_commit"], "source mismatch")
    run(
        "cmake",
        "-S",
        src,
        "-B",
        build,
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={prof['cuda_arch']}",
        "-DGGML_NATIVE=ON",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_UI=OFF",
        "-DGGML_CCACHE=OFF",
    )
    run("cmake", "--build", build, "--target", "llama-server", "--parallel", str(parallel))
    version_out = read(str(build / "bin/llama-server"), "--version")
    print(version_out, flush=True)
    provenance = {
        "runtime_url": p["runtime_url"],
        "runtime_commit": p["runtime_commit"],
        "cuda_arch": prof["cuda_arch"],
        "llama_server_version": version_out,
    }
    (root / "runtime-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def verify_artifact(path: Path, entry: dict) -> None:
    require(
        path.is_file() and path.stat().st_size == entry["size"] and digest(path) == entry["sha256"],
        f"invalid or missing artifact {path}",
    )
    print("verified", path, entry["sha256"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Glimmer 1.5 30B NVFP4 cloud bootstrap")
    parser.add_argument(
        "mode",
        choices=["plan", "deps", "preflight", "runtime", "model", "verify"],
    )
    parser.add_argument(
        "--pins",
        type=Path,
        default=Path(__file__).with_name("pins-glimmer-nvfp4-gguf.json"),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/content/bitdraft-glimmer-nvfp4"),
    )
    parser.add_argument(
        "--gpu-profile",
        choices=sorted(GPU_PROFILES),
        default="g4",
    )
    parser.add_argument(
        "--feature-scratch-gib",
        type=int,
        default=0,
        help="Extra GiB of scratch space to require (e.g., 130 for 10K INT8 screen features).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=min(16, max(4, os.cpu_count() or 8)),
    )
    args = parser.parse_args()
    p = json.loads(args.pins.read_text())
    validate(p)
    total_bytes = sum(x["size"] for x in p["files"])
    print(
        "pins",
        digest(args.pins),
        p["target_family"],
        p["precision"],
        p["repo"],
        p["revision"],
        p["runtime_commit"],
        total_bytes,
        flush=True,
    )
    if args.mode == "plan":
        for entry in p["files"]:
            repo = entry.get("repo", p["repo"])
            rev = entry.get("revision", p["revision"])
            print(
                f"  artifact role={entry.get('role', 'unspecified')} "
                f"local={local_filename(entry)} bytes={entry['size']} "
                f"src=https://huggingface.co/{repo}/resolve/{rev}/{entry['name']}",
                flush=True,
            )
        return
    if args.mode == "deps":
        print(json.dumps(check_runtime_deps(), indent=2, sort_keys=True), flush=True)
        return
    root = args.root.resolve()
    if args.mode != "verify":
        root.mkdir(parents=True, exist_ok=True)
        preflight(
            root,
            p,
            gpu_profile=args.gpu_profile,
            feature_scratch_gib=args.feature_scratch_gib,
        )
    if args.mode == "runtime":
        build_runtime(root, p, gpu_profile=args.gpu_profile, parallel=args.parallel)
    if args.mode in ("model", "verify"):
        for entry in p["files"]:
            path = root / local_filename(entry)
            if args.mode == "model" and not path.exists():
                repo = entry.get("repo", p["repo"])
                rev = entry.get("revision", p["revision"])
                url = f"https://huggingface.co/{repo}/resolve/{rev}/{entry['name']}"
                tmp = path.with_name(path.name + ".part")
                if not tmp.exists() or tmp.stat().st_size < entry["size"]:
                    run("curl", "-fLsS", "--retry", "4", "-C", "-", "-o", tmp, url)
                verify_artifact(tmp, entry)
                tmp.rename(path)
            else:
                verify_artifact(path, entry)


if __name__ == "__main__":
    main()
