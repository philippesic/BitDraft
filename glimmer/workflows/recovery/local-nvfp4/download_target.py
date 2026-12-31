#!/usr/bin/env python3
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
import urllib.parse

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
PINS_PATH = REPO_ROOT / "artifacts" / "recovery" / "cloud" / "pins-glimmer-nvfp4-gguf.json"
OUT_DIR = pathlib.Path(__file__).resolve().parent
MODELS_DIR = OUT_DIR / "models"
CHUNKS_DIR = MODELS_DIR / ".chunks"
SUBCHUNKS_DIR = MODELS_DIR / ".subchunks"
RECEIPT_PATH = OUT_DIR / "target_download_receipt.json"
LEGACY_NUM_CHUNKS = 8
SUBCHUNK_BYTES = 128 * 1024 * 1024
MAX_WORKERS = 16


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


def sha256_file(path: pathlib.Path) -> tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
            size += len(buf)
    return size, h.hexdigest()


def download_segment(
    seg_path: pathlib.Path,
    start: int,
    end: int,
    url: str,
    token: str | None,
) -> tuple[pathlib.Path, int, float]:
    expected = end - start + 1
    if seg_path.exists() and seg_path.stat().st_size == expected:
        return seg_path, expected, 0.0
    if seg_path.exists() and seg_path.stat().st_size > expected:
        seg_path.unlink()

    t0 = time.monotonic()
    for attempt in range(1, 16):
        existing = seg_path.stat().st_size if seg_path.exists() else 0
        if existing == expected:
            return seg_path, expected, time.monotonic() - t0
        if existing > expected:
            seg_path.unlink()
            existing = 0

        req_start = start + existing
        cmd = [
            "curl",
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "--connect-timeout",
            "20",
            "--speed-limit",
            "65536",
            "--speed-time",
            "30",
            "--max-time",
            "600",
            "-r",
            f"{req_start}-{end}",
            url,
        ]
        stdin_cfg = ""
        if token:
            cmd.extend(["-K", "-"])
            stdin_cfg = f'header = "Authorization: Bearer {token}"\n'

        mode = "ab" if existing > 0 else "wb"
        with seg_path.open(mode) as out_f:
            res = subprocess.run(
                cmd,
                input=stdin_cfg.encode("utf-8") if stdin_cfg else None,
                stdout=out_f,
                stderr=subprocess.PIPE,
                check=False,
            )
        got = seg_path.stat().st_size if seg_path.exists() else 0
        if res.returncode == 0 and got == expected:
            dt = time.monotonic() - t0
            return seg_path, expected, dt
        err = res.stderr.decode("utf-8", errors="replace").strip()
        if attempt < 15:
            time.sleep(min(2 * attempt, 10))
        else:
            raise RuntimeError(
                f"{seg_path.name} failed after {attempt} attempts "
                f"(rc={res.returncode}, got={got}/{expected}): {err}"
            )
    raise RuntimeError(f"Unreachable for {seg_path.name}")


def main() -> int:
    pins = json.loads(PINS_PATH.read_text(encoding="utf-8"))
    if pins.get("precision") != "NVFP4":
        raise SystemExit(f"Refusing non-NVFP4 pin: {pins.get('precision')!r}")
    target = next(f for f in pins["files"] if f["role"] == "target")
    name = target["name"]
    if any(bad in name.upper() for bad in ("IQ2", "IQ3", "IQ4")):
        raise SystemExit(f"Refusing forbidden quant filename: {name}")

    repo = pins["repo"]
    rev = pins["revision"]
    expected_size = int(target["size"])
    expected_sha256 = str(target["sha256"]).lower()
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(name, safe='/')}"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / pathlib.Path(name).name

    if dest.exists() and dest.stat().st_size == expected_size:
        size, digest = sha256_file(dest)
        if size == expected_size and digest == expected_sha256:
            print(f"[cached] {dest} verified ({size:,} B, sha256={digest})", flush=True)
            RECEIPT_PATH.write_text(
                json.dumps(
                    {
                        "status": "cached_verified",
                        "repo": repo,
                        "revision": rev,
                        "file": name,
                        "path": str(dest),
                        "size": size,
                        "sha256": digest,
                        "notes": target.get("notes", ""),
                        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            return 0
        dest.unlink()

    token = load_hf_token()
    SUBCHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    # Build ordered list of segments preserving any bytes already downloaded in legacy chunk-XX.part
    legacy_chunk_size = (expected_size + LEGACY_NUM_CHUNKS - 1) // LEGACY_NUM_CHUNKS
    ordered_segments: list[tuple[pathlib.Path, int, int, bool]] = []
    preserved_bytes = 0

    for i in range(LEGACY_NUM_CHUNKS):
        c_start = i * legacy_chunk_size
        c_end = min(expected_size - 1, (i + 1) * legacy_chunk_size - 1)
        if c_start > c_end:
            continue
        c_len = c_end - c_start + 1
        legacy_path = CHUNKS_DIR / f"chunk-{i:02d}.part"
        existing = 0
        if legacy_path.exists():
            st = legacy_path.stat().st_size
            if 0 < st <= c_len:
                existing = st
                preserved_bytes += existing
                ordered_segments.append((legacy_path, c_start, c_start + existing - 1, True))

        rem_start = c_start + existing
        sub_idx = 0
        while rem_start <= c_end:
            rem_end = min(c_end, rem_start + SUBCHUNK_BYTES - 1)
            seg_path = SUBCHUNKS_DIR / f"c{i:02d}_s{sub_idx:03d}_{rem_start}_{rem_end}.part"
            ordered_segments.append((seg_path, rem_start, rem_end, False))
            rem_start = rem_end + 1
            sub_idx += 1

    to_fetch = [(p, s, e) for (p, s, e, done) in ordered_segments if not done]
    remaining_bytes = sum(e - s + 1 for _, s, e in to_fetch)
    print(
        f"Preserving {preserved_bytes / (1024**3):.2f} GiB across legacy chunks; "
        f"fetching {len(to_fetch)} segments ({remaining_bytes / (1024**3):.2f} GiB) with {MAX_WORKERS} workers...",
        flush=True,
    )

    t0 = time.monotonic()
    completed = 0
    done_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(download_segment, p, s, e, url, token) for p, s, e in to_fetch]
        for fut in concurrent.futures.as_completed(futs):
            _, nbytes, _ = fut.result()
            completed += 1
            done_bytes += nbytes
            if completed % 10 == 0 or completed == len(to_fetch):
                dt = time.monotonic() - t0
                rate = (done_bytes / (1024**2)) / max(dt, 1e-6)
                print(
                    f"[{completed}/{len(to_fetch)}] {(preserved_bytes + done_bytes) / (1024**3):.2f} / "
                    f"{expected_size / (1024**3):.2f} GiB ({rate:.1f} MiB/s avg)",
                    flush=True,
                )

    dl_s = time.monotonic() - t0
    print(f"All segments complete in {dl_s:.1f}s. Assembling + hashing...", flush=True)

    part_out = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    written = 0
    with part_out.open("wb") as out_f:
        for seg_path, s, e, _ in ordered_segments:
            exp_len = e - s + 1
            got_len = 0
            with seg_path.open("rb") as in_f:
                while True:
                    buf = in_f.read(16 * 1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)
                    h.update(buf)
                    got_len += len(buf)
            if got_len != exp_len:
                raise RuntimeError(f"Segment {seg_path} length mismatch: {got_len} != {exp_len}")
            written += got_len

    digest = h.hexdigest()
    if written != expected_size:
        raise RuntimeError(f"Assembled size mismatch: {written} != {expected_size}")
    if digest != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch: {digest} != {expected_sha256}")

    part_out.replace(dest)
    shutil.rmtree(CHUNKS_DIR, ignore_errors=True)
    shutil.rmtree(SUBCHUNKS_DIR, ignore_errors=True)
    total_s = time.monotonic() - t0
    print(f"[VERIFIED] {dest} ({written:,} B, sha256={digest}, total={total_s:.1f}s)", flush=True)
    RECEIPT_PATH.write_text(
        json.dumps(
            {
                "status": "downloaded_verified",
                "repo": repo,
                "revision": rev,
                "file": name,
                "path": str(dest),
                "size": written,
                "sha256": digest,
                "download_seconds": round(dl_s, 2),
                "total_seconds": round(total_s, 2),
                "notes": target.get("notes", ""),
                "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
