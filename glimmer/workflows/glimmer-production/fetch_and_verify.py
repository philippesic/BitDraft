#!/usr/bin/env python3
"""Download and verify pinned Meta Muse-Glimmer-1.5-30B production assets."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
CHUNK_BYTES = 128 * 1024 * 1024  # 128 MiB per HTTP range chunk
MAX_RANGE_WORKERS = 16

TARGETS: list[dict[str, Any]] = [
    {
        "local_dir": "Muse-Glimmer-1.5-30B-NVFP4",
        "repo_id": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        "revision": "10be8b0abc62ea899ac715f7d9ad29517b203604",
        "role": "official_target_nvfp4",
        "exclude_suffixes": [],
    },
    {
        "local_dir": "Muse-Glimmer-1.5-30B-NVFP4-assistant",
        "repo_id": "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
        "revision": "29586efd3008f8df8f0c6fd573ec283e3cd85e43",
        "role": "matched_nvfp4_assistant",
        "exclude_suffixes": [],
    },
    {
        "local_dir": "Muse-Glimmer-1.5-30B-assistant",
        "repo_id": "meta-models/Muse-Glimmer-1.5-30B-assistant",
        "revision": "f8417c127ef82fd30337acd210ea2a89c9f9f65c",
        "role": "original_bf16_assistant",
        "exclude_suffixes": [],
    },
    {
        "local_dir": "Muse-Glimmer-1.5-30B-tokenizer-config",
        "repo_id": "meta-models/Muse-Glimmer-1.5-30B",
        "revision": "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        "role": "target_tokenizer_and_config",
        "exclude_suffixes": [".safetensors"],
    },
]


def load_hf_token() -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok:
        return env_tok.strip()
    tok_file = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    if tok_file.exists():
        val = tok_file.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def api_json(url: str, token: str | None) -> Any:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def hash_file(path: pathlib.Path) -> tuple[int, str, str]:
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1()
    git_sha1.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            sha256.update(chunk)
            git_sha1.update(chunk)
    return size, sha256.hexdigest(), git_sha1.hexdigest()


def verify_entry(entry: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    dest = ROOT / entry["local_path"]
    if not dest.exists():
        return False, {"error": "missing"}
    size, sha256, git_sha1 = hash_file(dest)
    if size != entry["expected_size"]:
        return False, {
            "error": f"size mismatch: got {size}, expected {entry['expected_size']}",
            "actual_size": size,
            "sha256": sha256,
            "git_blob_sha1": git_sha1,
        }
    if entry["is_lfs"]:
        ok = sha256 == entry["expected_lfs_sha256"]
        if not ok:
            return False, {
                "error": f"lfs sha256 mismatch: got {sha256}, expected {entry['expected_lfs_sha256']}",
                "actual_size": size,
                "sha256": sha256,
                "git_blob_sha1": git_sha1,
            }
    else:
        ok = git_sha1 == entry["expected_git_blob_sha1"]
        if not ok:
            return False, {
                "error": f"git blob sha1 mismatch: got {git_sha1}, expected {entry['expected_git_blob_sha1']}",
                "actual_size": size,
                "sha256": sha256,
                "git_blob_sha1": git_sha1,
            }
    return True, {
        "actual_size": size,
        "sha256": sha256,
        "git_blob_sha1": git_sha1,
        "verified": True,
    }


def run_curl(
    url: str,
    out_path: pathlib.Path,
    token: str | None,
    byte_range: tuple[int, int] | None = None,
    resume: bool = False,
) -> None:
    cmd = [
        "curl",
        "-L",
        "--fail",
        "--silent",
        "--show-error",
        "--retry",
        "8",
        "--retry-delay",
        "3",
        "--retry-connrefused",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "65536",
        "--speed-time",
        "45",
        "-o",
        str(out_path),
    ]
    if byte_range is not None:
        cmd.extend(["-r", f"{byte_range[0]}-{byte_range[1]}"])
    elif resume:
        cmd.extend(["-C", "-"])
    cmd.append(url)
    stdin_cfg = None
    if token:
        cmd.extend(["-K", "-"])
        stdin_cfg = f'header = "Authorization: Bearer {token}"\n'.encode("utf-8")

    last_err = ""
    for attempt in range(4):
        res = subprocess.run(
            cmd,
            input=stdin_cfg,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if res.returncode == 0:
            if byte_range is not None:
                want = byte_range[1] - byte_range[0] + 1
                got = out_path.stat().st_size if out_path.exists() else -1
                if got == want:
                    return
                last_err = f"range size mismatch: got {got}, want {want}"
                if out_path.exists():
                    out_path.unlink()
            else:
                return
        else:
            last_err = res.stderr.decode("utf-8", errors="replace").strip()
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"curl failed for {out_path.name}: {last_err}")


def download_small(entry: dict[str, Any], token: str | None) -> dict[str, Any]:
    dest = ROOT / entry["local_path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == entry["expected_size"]:
        ok, info = verify_entry(entry)
        if ok:
            return {"status": "cached_verified", **info}
        dest.unlink()

    part = dest.with_name(dest.name + ".part")
    t0 = time.monotonic()
    run_curl(entry["url"], part, token, byte_range=None, resume=True)
    part.replace(dest)
    dt = time.monotonic() - t0
    ok, info = verify_entry(entry)
    if not ok:
        raise RuntimeError(f"verification failed for {entry['local_path']}: {info}")
    print(
        f"[OK] {entry['local_path']} ({entry['expected_size']:,} B, {dt:.1f}s) "
        f"sha256={info['sha256'][:16]}...",
        flush=True,
    )
    return {"status": "downloaded_verified", "elapsed_s": round(dt, 2), **info}


def download_large_chunked(entry: dict[str, Any], token: str | None) -> dict[str, Any]:
    dest = ROOT / entry["local_path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == entry["expected_size"]:
        ok, info = verify_entry(entry)
        if ok:
            print(
                f"[CACHED] {entry['local_path']} ({entry['expected_size']:,} B) "
                f"sha256={info['sha256'][:16]}...",
                flush=True,
            )
            return {"status": "cached_verified", **info}
        dest.unlink()

    part = dest.with_name(dest.name + ".part")
    total = entry["expected_size"]
    prefix_len = part.stat().st_size if part.exists() else 0
    if prefix_len > total:
        part.unlink()
        prefix_len = 0

    chunk_dir = dest.parent / f".chunks_{dest.name}"
    chunk_dir.mkdir(exist_ok=True)

    ranges: list[tuple[int, int, int]] = []
    pos = prefix_len
    idx = 0
    while pos < total:
        end = min(pos + CHUNK_BYTES - 1, total - 1)
        ranges.append((idx, pos, end))
        pos = end + 1
        idx += 1

    t0 = time.monotonic()
    rem_bytes = total - prefix_len
    print(
        f"[START] {entry['local_path']}: prefix={prefix_len / (1024**2):.1f} MiB, "
        f"remaining={rem_bytes / (1024**2):.1f} MiB in {len(ranges)} chunks",
        flush=True,
    )

    def fetch_chunk(item: tuple[int, int, int]) -> int:
        cidx, start, end = item
        want = end - start + 1
        cpath = chunk_dir / f"c{cidx:04d}_{start}_{end}.bin"
        if cpath.exists() and cpath.stat().st_size == want:
            return want
        ctmp = chunk_dir / f"c{cidx:04d}_{start}_{end}.tmp"
        run_curl(entry["url"], ctmp, token, byte_range=(start, end))
        ctmp.replace(cpath)
        return want

    done_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_RANGE_WORKERS) as ex:
        futs = {ex.submit(fetch_chunk, r): r for r in ranges}
        for fut in concurrent.futures.as_completed(futs):
            done_bytes += fut.result()
            dt_now = max(time.monotonic() - t0, 1e-6)
            rate = (done_bytes / (1024 * 1024)) / dt_now
            if len(ranges) <= 8 or (done_bytes // CHUNK_BYTES) % 4 == 0 or done_bytes == rem_bytes:
                print(
                    f"  [PROG] {dest.name}: {(prefix_len + done_bytes) / (1024**2):.0f}/"
                    f"{total / (1024**2):.0f} MiB ({rate:.1f} MiB/s)",
                    flush=True,
                )

    # Assemble into part (appending after prefix_len)
    with part.open("ab" if prefix_len > 0 else "wb") as sink:
        for cidx, start, end in ranges:
            cpath = chunk_dir / f"c{cidx:04d}_{start}_{end}.bin"
            with cpath.open("rb") as src:
                shutil.copyfileobj(src, sink, length=8 * 1024 * 1024)
            cpath.unlink()
    shutil.rmtree(chunk_dir, ignore_errors=True)
    part.replace(dest)

    dt = time.monotonic() - t0
    ok, info = verify_entry(entry)
    if not ok:
        # If pre-existing prefix was corrupt, retry clean from byte 0 once
        if prefix_len > 0:
            print(
                f"[RETRY] {entry['local_path']} verification failed after prefix resume "
                f"({info.get('error')}); retrying clean from 0...",
                flush=True,
            )
            dest.unlink(missing_ok=True)
            return download_large_chunked(entry, token)
        raise RuntimeError(f"verification failed for {entry['local_path']}: {info}")

    rate = (rem_bytes / (1024 * 1024)) / max(dt, 1e-6)
    print(
        f"[OK] {entry['local_path']} ({total:,} B, {dt:.1f}s, {rate:.1f} MiB/s) "
        f"sha256={info['sha256'][:16]}...",
        flush=True,
    )
    return {"status": "downloaded_verified", "elapsed_s": round(dt, 2), **info}


def main() -> int:
    token = load_hf_token()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    repo_manifests: list[dict[str, Any]] = []
    all_entries: list[dict[str, Any]] = []

    for tgt in TARGETS:
        repo_id = tgt["repo_id"]
        rev = tgt["revision"]
        info = api_json(f"https://huggingface.co/api/models/{repo_id}/revision/{rev}", token)
        tree = api_json(
            f"https://huggingface.co/api/models/{repo_id}/tree/{rev}?recursive=1",
            token,
        )
        card = info.get("cardData") or {}
        repo_entry: dict[str, Any] = {
            "role": tgt["role"],
            "repo_id": repo_id,
            "revision": rev,
            "local_dir": tgt["local_dir"],
            "gated": info.get("gated"),
            "private": info.get("private"),
            "license": card.get("license"),
            "base_model": card.get("base_model"),
            "last_modified": info.get("lastModified"),
            "excluded_suffixes": tgt["exclude_suffixes"],
            "excluded_files": [],
            "files": [],
        }

        for item in sorted(tree, key=lambda x: x.get("path", "")):
            if item.get("type") != "file":
                continue
            rpath = item["path"]
            if any(rpath.endswith(suf) for suf in tgt["exclude_suffixes"]):
                repo_entry["excluded_files"].append(
                    {
                        "repo_path": rpath,
                        "size": item.get("size"),
                        "lfs_sha256": (item.get("lfs") or {}).get("oid"),
                    }
                )
                continue
            lfs = item.get("lfs")
            quoted_path = urllib.parse.quote(rpath, safe="/")
            file_entry = {
                "repo_id": repo_id,
                "revision": rev,
                "repo_path": rpath,
                "local_path": f"{tgt['local_dir']}/{rpath}",
                "url": f"https://huggingface.co/{repo_id}/resolve/{rev}/{quoted_path}",
                "expected_size": int(item["size"]),
                "is_lfs": isinstance(lfs, dict),
                "expected_lfs_sha256": lfs.get("oid") if isinstance(lfs, dict) else None,
                "expected_git_blob_sha1": item.get("oid"),
            }
            repo_entry["files"].append(file_entry)
            all_entries.append(file_entry)

        repo_manifests.append(repo_entry)

    small_entries = [e for e in all_entries if e["expected_size"] < 50 * 1024 * 1024]
    large_entries = [e for e in all_entries if e["expected_size"] >= 50 * 1024 * 1024]

    if mode != "verify":
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(download_small, e, token): e for e in small_entries}
            for fut in concurrent.futures.as_completed(futs):
                futs[fut].update(fut.result())
        if mode != "small":
            # Download large files one by one with 16 parallel HTTP range workers per file
            # so each file finishes, verifies, and frees chunk temp files immediately.
            for e in large_entries:
                e.update(download_large_chunked(e, token))

    if mode != "small":
        failures: list[str] = []
        sha_lines: list[str] = []
        for e in all_entries:
            if not e.get("verified"):
                ok, info = verify_entry(e)
                e.update(info)
                if not ok:
                    failures.append(f"{e['local_path']}: {info}")
                    continue
            sha_lines.append(f"{e['sha256']}  {e['local_path']}")

        manifest = {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "verified_file_count": sum(1 for e in all_entries if e.get("verified")),
            "total_file_count": len(all_entries),
            "total_verified_bytes": sum(
                e["actual_size"] for e in all_entries if e.get("verified")
            ),
            "failures": failures,
            "repositories": repo_manifests,
        }
        (ROOT / "MANIFEST.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        (ROOT / "SHA256SUMS").write_text(
            "\n".join(sha_lines) + "\n", encoding="utf-8"
        )
        if failures:
            print("FAILURES:", failures, file=sys.stderr)
            return 1
        print(
            f"ALL VERIFIED: {manifest['verified_file_count']}/{manifest['total_file_count']} files, "
            f"{manifest['total_verified_bytes']:,} bytes ({manifest['total_verified_bytes'] / (1024**3):.2f} GiB)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
