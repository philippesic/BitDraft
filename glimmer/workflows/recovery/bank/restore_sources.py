from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/philip/BitDraft")
sys.path.insert(0, str(ROOT))

from bitdraft.data import sources

DEST_ROOT = ROOT / "artifacts/sources"
MANIFEST_PATH = DEST_ROOT / "manifest-v1.json"
SUMS_PATH = DEST_ROOT / "SHA256SUMS"

CHUNK_SIZE = 32 * 1024 * 1024  # 32 MiB per HTTP range chunk
RANGED_THRESHOLD = 64 * 1024 * 1024  # use ranged parallel chunks above 64 MiB

# Exact 23 admitted sources for the 500K bank (115 shards + 3 companions = 118 files).
USED_KINDS: tuple[str, ...] = (
    "nemotron",
    "oss-instruct",
    "opencodeinstruct",
    "oasst1",
    "oasst2-trees",
    "nemotron-if-chat",
    "gsm8k",
    "orca-math",
    "swe-rebench",
    "swe-hero",
    "open-swe-traces",
    "nemotron-terminal",
    "common-pile-news",
    "common-pile-arxiv",
    "common-pile-pes2o",
    "govreport",
    "qasper",
    "pg19",
    "aya",
    "toolace-multiturn",
    "hermes",
    "nemotron-agentic",
    "toucan",
)

SLUG_MAP: dict[str, str] = {
    "nemotron": "nemotron-v2",
    "toolace-multiturn": "toolace",
    "toucan": "toucan-1.5m",
}

FLAT_BASENAME_KINDS = frozenset(
    {
        "oss-instruct",
        "oasst1",
        "oasst2-trees",
        "gsm8k",
        "orca-math",
        "swe-rebench",
        "swe-hero",
        "common-pile-news",
        "common-pile-arxiv",
        "common-pile-pes2o",
        "govreport",
        "qasper",
        "pg19",
        "aya",
        "toolace-multiturn",
        "hermes",
    }
)

COMPANION_REMOTE_PATH: dict[str, str] = {
    "swe-hero": "tools.json",
    "swe-rebench": "tools.json",
    "oasst2-trees": "data/train-00000-of-00001-88ba0162028a73fc.parquet",
}


def load_hf_token() -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    tok_path = Path.home() / ".cache/huggingface/token"
    if tok_path.is_file():
        val = tok_path.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def build_plan() -> list[dict[str, str]]:
    plan: list[dict[str, str]] = []
    for kind in USED_KINDS:
        repo, lic, rev, _ = sources.ADAPTERS[kind]
        slug = SLUG_MAP.get(kind, kind)
        files = sorted(sources.TRAINING_FILES[kind].items(), key=lambda kv: kv[1])
        for expected_sha, remote_rel in files:
            local_rel = Path(remote_rel).name if kind in FLAT_BASENAME_KINDS else remote_rel
            if kind == "qasper":
                url = f"https://qasper-dataset.s3-us-west-2.amazonaws.com/{remote_rel}"
                use_auth = "0"
            else:
                url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{remote_rel}"
                use_auth = "1"
            plan.append(
                {
                    "kind": kind,
                    "role": "shard",
                    "slug": slug,
                    "repository": repo,
                    "revision": rev,
                    "license": lic,
                    "remote_rel": remote_rel,
                    "local_rel": f"{slug}/{local_rel}",
                    "expected_sha256": expected_sha,
                    "url": url,
                    "use_auth": use_auth,
                }
            )
        if kind in sources.COMPANIONS:
            local_name, comp_sha = sources.COMPANIONS[kind]
            remote_rel = COMPANION_REMOTE_PATH[kind]
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{remote_rel}"
            plan.append(
                {
                    "kind": kind,
                    "role": "companion",
                    "slug": slug,
                    "repository": repo,
                    "revision": rev,
                    "license": lic,
                    "remote_rel": remote_rel,
                    "local_rel": f"{slug}/{local_name}",
                    "expected_sha256": comp_sha,
                    "url": url,
                    "use_auth": "1",
                }
            )
    return plan


def make_headers(item: dict[str, str], token: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": "BitDraft/1.3"}
    if item["use_auth"] == "1" and token:
        headers["Authorization"] = f"Bearer {token}"
    if extra:
        headers.update(extra)
    return headers


def probe_range_size(item: dict[str, str], token: str | None) -> int | None:
    req = urllib.request.Request(
        item["url"],
        headers=make_headers(item, token, {"Range": "bytes=0-0"}),
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status == 206:
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr:
                    total_s = cr.rsplit("/", 1)[1].strip()
                    if total_s.isdigit():
                        return int(total_s)
    except Exception:
        return None
    return None


def download_range_chunk(
    url: str,
    headers_base: dict[str, str],
    fd: int,
    start: int,
    end: int,
    label: str,
) -> int:
    expected_len = end - start + 1
    for attempt in range(6):
        try:
            headers = dict(headers_base)
            headers["Range"] = f"bytes={start}-{end}"
            req = urllib.request.Request(url, headers=headers)
            pos = start
            got = 0
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    raise IOError(f"expected HTTP 206, got {resp.status}")
                while True:
                    buf = resp.read(512 * 1024)
                    if not buf:
                        break
                    os.pwrite(fd, buf, pos)
                    pos += len(buf)
                    got += len(buf)
            if got != expected_len:
                raise IOError(f"short range read: got {got} != {expected_len}")
            return got
        except Exception as exc:
            if attempt == 5:
                raise RuntimeError(f"Range chunk failed {label} [{start}-{end}]: {exc}") from exc
            time.sleep(min(2 * (attempt + 1), 10))
    raise AssertionError("unreachable")


def download_ranged(item: dict[str, str], token: str | None, tmp: Path, total_size: int) -> int:
    headers_base = make_headers(item, token)
    ranges: list[tuple[int, int]] = []
    offset = 0
    while offset < total_size:
        end = min(offset + CHUNK_SIZE - 1, total_size - 1)
        ranges.append((offset, end))
        offset = end + 1

    fd = os.open(tmp, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, total_size)
        workers = min(8, len(ranges))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as cpool:
            futs = [
                cpool.submit(download_range_chunk, item["url"], headers_base, fd, s, e, item["local_rel"])
                for s, e in ranges
            ]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        os.fsync(fd)
    finally:
        os.close(fd)
    return total_size


def download_single(item: dict[str, str], token: str | None, tmp: Path) -> int:
    req = urllib.request.Request(item["url"], headers=make_headers(item, token))
    total = 0
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        cl = resp.headers.get("Content-Length")
        expected_cl = int(cl) if cl and cl.isdigit() else None
        while chunk := resp.read(1024 * 1024):
            out.write(chunk)
            total += len(chunk)
        out.flush()
        os.fsync(out.fileno())
    if expected_cl is not None and total != expected_cl:
        raise IOError(f"short stream read: got {total} != {expected_cl}")
    return total


def download_item(item: dict[str, str], token: str | None) -> dict[str, object]:
    dest = DEST_ROOT / item["local_rel"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = item["expected_sha256"]

    if dest.is_file():
        actual = sha256_file(dest)
        if actual != expected:
            raise RuntimeError(
                f"Existing asset checksum mismatch at {dest}: got {actual}, expected {expected}"
            )
        return {
            **item,
            "bytes": dest.stat().st_size,
            "sha256": actual,
            "cached": True,
        }

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(5):
        try:
            t0 = time.monotonic()
            total_size = probe_range_size(item, token)
            if total_size is not None and total_size >= RANGED_THRESHOLD:
                total = download_ranged(item, token, tmp, total_size)
                mode = "ranged"
            else:
                total = download_single(item, token, tmp)
                mode = "single"
            actual = sha256_file(tmp)
            if actual != expected:
                tmp.unlink(missing_ok=True)
                raise IOError(f"digest mismatch: got {actual[:16]}, expected {expected[:16]}")
            os.replace(tmp, dest)
            dt = max(time.monotonic() - t0, 1e-3)
            mb = total / (1024 * 1024)
            print(
                f"OK {item['local_rel']} ({mb:.1f} MiB in {dt:.1f}s = {mb/dt:.1f} MiB/s, {mode}) sha={actual[:12]}",
                flush=True,
            )
            return {
                **item,
                "bytes": total,
                "sha256": actual,
                "cached": False,
            }
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(f"Failed {item['local_rel']}: {exc}") from exc
            wait_s = 3 * (attempt + 1)
            print(f"RETRY {item['local_rel']} attempt={attempt+1} err={exc}", flush=True)
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def main() -> None:
    token = load_hf_token()
    if not token:
        raise RuntimeError("Missing Hugging Face token in ~/.cache/huggingface/token or HF_TOKEN")
    plan = build_plan()
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    cached_count = sum(1 for item in plan if (DEST_ROOT / item["local_rel"]).is_file())
    print(
        f"Starting ranged pinned source restoration: {len(plan)} total ({cached_count} already on disk) -> {DEST_ROOT}",
        flush=True,
    )

    results: list[dict[str, object]] = []
    done = 0
    t0 = time.monotonic()
    # 2 concurrent files x up to 8 ranged chunks = up to 16 parallel HTTP streams
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        future_map = {pool.submit(download_item, item, token): item for item in plan}
        for fut in concurrent.futures.as_completed(future_map):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 10 == 0 or done == len(plan):
                gib = sum(int(r["bytes"]) for r in results) / (1024**3)
                print(
                    f"PROGRESS files={done}/{len(plan)} total_gib={gib:.2f} elapsed_s={time.monotonic()-t0:.1f}",
                    flush=True,
                )

    results.sort(key=lambda r: str(r["local_rel"]))
    checked_dirs: set[tuple[str, Path]] = set()
    for r in results:
        kind = str(r["kind"])
        if kind in sources.COMPANIONS and r["role"] == "shard":
            parent = (DEST_ROOT / str(r["local_rel"])).parent
            key = (kind, parent)
            if key not in checked_dirs:
                sources.verify_companion(kind, parent)
                checked_dirs.add(key)

    total_bytes = sum(int(r["bytes"]) for r in results)
    manifest = {
        "schema": "bitdraft-sources-manifest-v1",
        "restored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "file_count": len(results),
        "total_bytes": total_bytes,
        "files": [
            {
                "kind": r["kind"],
                "role": r["role"],
                "repository": r["repository"],
                "revision": r["revision"],
                "license": r["license"],
                "remote_rel": r["remote_rel"],
                "local_rel": r["local_rel"],
                "bytes": r["bytes"],
                "sha256": r["sha256"],
            }
            for r in results
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    SUMS_PATH.write_text(
        "".join(f"{r['sha256']}  {r['local_rel']}\n" for r in results),
        encoding="utf-8",
    )
    print(
        f"SOURCES_RESTORE_COMPLETE files={len(results)} total_gib={total_bytes/(1024**3):.2f} elapsed_s={time.monotonic()-t0:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
