from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/philip/BitDraft/artifacts/sources")

JOBS: list[tuple[str, str, str, list[str]]] = [
    (
        "common-pile-news",
        "common-pile/news_filtered",
        "59aaa8f104e189e6fb8033f0ed319c5c343a03b1",
        ["news-dolma-0000.json.gz"],
    ),
    (
        "common-pile-arxiv",
        "common-pile/arxiv_papers_filtered",
        "033cf7f53f9b348deec868c1a5a48484f3ee9e52",
        ["arxiv-papers-0000.json.gz", "arxiv-papers-0001.json.gz"],
    ),
    (
        "common-pile-pes2o",
        "common-pile/peS2o_filtered",
        "297747513bfb0ff1fbf61ddad3b03319d0f04597",
        ["peS2o-0000.json.gz", "peS2o-0001.json.gz"],
    ),
    (
        "nemotron-if-chat",
        "nvidia/Nemotron-Instruction-Following-Chat-v1",
        "83dcd3aded0d289b0bbc018d3f9af4c5dd4005df",
        ["data/structured_outputs.jsonl", "data/chat_if.jsonl"],
    ),
    (
        "nemotron-agentic",
        "nvidia/Nemotron-Agentic-v1",
        "ea36074628ef1a48692015d15980d3b9525d0b46",
        ["data/interactive_agent.jsonl", "data/tool_calling.jsonl"],
    ),
    (
        "toucan-1.5m",
        "Agent-Ark/Toucan-1.5M",
        "0df3cf37f2abefb380370cfb02eabea2a35ae782",
        [
            "SFT/train-00000-of-00003.parquet",
            "SFT/train-00001-of-00003.parquet",
            "SFT/train-00002-of-00003.parquet",
            "Qwen3/train-00000-of-00044.parquet",
            "Qwen3/train-00001-of-00044.parquet",
            "Qwen3/train-00002-of-00044.parquet",
            "Qwen3/train-00003-of-00044.parquet",
            "Qwen3/train-00004-of-00044.parquet",
            "Qwen3/train-00005-of-00044.parquet",
        ],
    ),
]


def expand_tree_jobs() -> list[tuple[str, str, str, list[str]]]:
    extra: list[tuple[str, str, str, list[str]]] = []

    # Open-SWE-Traces selected multi-scaffold shards
    swe_repo = "nvidia/Open-SWE-Traces"
    swe_sha = "ff9795fd83e47a856aacbbe8c3775ba5ec3100c8"
    with urllib.request.urlopen(
        f"https://huggingface.co/api/datasets/{swe_repo}/tree/{swe_sha}?recursive=1", timeout=30
    ) as r:
        swe_tree = json.loads(r.read())
    swe_prefixes = (
        "data/openhands/qwen38_27b/scale-swe/",
        "data/claudecode/qwen38_27b/scale-swe/",
        "data/opencode/qwen38_27b/scale-swe/",
        "data/sweagent/qwen38_27b/scale-swe/",
        "data/openhands/qwen38_27b/swe-rebench-v2/",
    )
    swe_files = sorted(
        f["path"]
        for f in swe_tree
        if f.get("type") == "file"
        and f["path"].endswith(".parquet")
        and f["path"].startswith(swe_prefixes)
    )
    extra.append(("open-swe-traces", swe_repo, swe_sha, swe_files))

    # Nemotron-Terminal-Corpus (swe + code + synthetic_tasks, excluding math.parquet)
    term_repo = "nvidia/Nemotron-Terminal-Corpus"
    term_sha = "67a3e039a1b07079c04dcf9d0d03fc5798e24fd9"
    with urllib.request.urlopen(
        f"https://huggingface.co/api/datasets/{term_repo}/tree/{term_sha}?recursive=1", timeout=30
    ) as r:
        term_tree = json.loads(r.read())
    term_files = sorted(
        f["path"]
        for f in term_tree
        if f.get("type") == "file"
        and f["path"].endswith(".parquet")
        and f["path"] != "dataset_adapters/math.parquet"
    )
    extra.append(("nemotron-terminal", term_repo, term_sha, term_files))
    return extra


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def download_one(item: tuple[str, str, str, str]) -> dict[str, object]:
    slug, repo, sha, rel = item
    dest = ROOT / slug / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{sha}/{rel}"
    if dest.is_file() and dest.stat().st_size > 0:
        digest = sha256_file(dest)
        return {
            "slug": slug,
            "repo": repo,
            "revision": sha,
            "rel": rel,
            "bytes": dest.stat().st_size,
            "sha256": digest,
            "cached": True,
        }
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            t0 = time.monotonic()
            h = hashlib.sha256()
            total = 0
            req = urllib.request.Request(url, headers={"User-Agent": "BitDraft/1.3"})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                while chunk := resp.read(1024 * 1024):
                    out.write(chunk)
                    h.update(chunk)
                    total += len(chunk)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, dest)
            dt = max(time.monotonic() - t0, 1e-3)
            mb = total / (1024 * 1024)
            print(
                f"OK  {slug}/{rel} ({mb:.1f} MiB in {dt:.1f}s = {mb/dt:.1f} MiB/s)",
                flush=True,
            )
            return {
                "slug": slug,
                "repo": repo,
                "revision": sha,
                "rel": rel,
                "bytes": total,
                "sha256": h.hexdigest(),
                "cached": False,
            }
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise RuntimeError(f"Failed {slug}/{rel}: {exc}") from exc
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def main() -> None:
    all_jobs = JOBS + expand_tree_jobs()
    tasks: list[tuple[str, str, str, str]] = []
    for slug, repo, sha, files in all_jobs:
        for rel in files:
            tasks.append((slug, repo, sha, rel))
    print(f"Starting download of {len(tasks)} pinned files into {ROOT} ...", flush=True)
    results: list[dict[str, object]] = []
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(download_one, tasks):
            results.append(res)
    total_gb = sum(int(r["bytes"]) for r in results) / (1024**3)
    manifest_path = ROOT / "permissive-500k-pins.json"
    manifest_path.write_text(
        json.dumps(
            {
                "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "files": results,
                "total_bytes": sum(int(r["bytes"]) for r in results),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"DONE: {len(results)} files ({total_gb:.2f} GiB) in {time.monotonic()-t0:.1f}s -> {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
