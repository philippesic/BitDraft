from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bitdraft.data import overlap
from bitdraft.glimmer.data.template import GlimmerTemplateRenderer, NativeGlimmerTokenizer
from bitdraft.glimmer.data.writer import prepare_glimmer_item
from bitdraft.io import canonical_json, sha256_bytes, sha256_file

from .glimmer_bank import task_texts
from .glimmer_review import ROOT, Reference, check_pin, inputs, protected, require

TARGET = Path("artifacts/recovery/local-nvfp4/models/Muse-Glimmer-1.5-30B-NVFP4.gguf")
TARGET_PIN = "5d663ba8062efe86452504283ce17ade96e9696582b7a2e82a712dfb21308a24"
BINARY = ROOT / "tokenize-v2"
GUARD: Reference
RESERVE: overlap.Index


def batch(job: tuple[Path, int, bytes]) -> tuple[int, list[tuple[int, str]]]:
    out, index, data = job
    errors = []
    count = 0
    renderer = GlimmerTemplateRenderer()
    with NativeGlimmerTokenizer(BINARY, TARGET, out / f"native-{index}.log", renderer) as tokenizer:
        for line in data.splitlines():
            row = json.loads(line)
            ordinal = row["bank_ordinal"]
            text = renderer.render(
                row["messages"], row["tools"], reasoning_effort=row["reasoning_effort"]
            )
            require(sha256_bytes(text.encode()) == row["rendered_sha256"], "render drift")
            try:
                item = prepare_glimmer_item(row, tokenizer, 0)
                require(
                    len(item.prompt) <= 16384 and len(item.prompt) + item.cap <= 18432,
                    "token bounds",
                )
            except ValueError:
                errors.append((ordinal, "native_tokenization"))
            if any(GUARD.hit(t) for t in task_texts(row)):
                errors.append((ordinal, "protected_task"))
            if index < 100000 and any(RESERVE.matches({"text": t}) for t in task_texts(row)):
                errors.append((ordinal, "reserve_task"))
            count += 1
    return count, errors


def run(bank: Path, digest: str, out: Path) -> None:
    global GUARD, RESERVE
    check_pin(bank / "manifest.json", digest)
    manifest = json.loads((bank / "manifest.json").read_bytes())
    for name in ["train.jsonl", "calibration.jsonl"]:
        check_pin(bank / name, manifest["files"][name])
    check_pin(TARGET, TARGET_PIN)
    out.mkdir(parents=True, exist_ok=False)
    print("verified target", TARGET_PIN, flush=True)
    GUARD = protected(inputs())
    RESERVE = overlap.Index()
    cal = (bank / "calibration.jsonl").read_bytes().splitlines()
    require(len(cal) == 64, "bad reserve size")
    for raw in cal:
        row = json.loads(raw)
        for t in task_texts(row):
            RESERVE.add(row["id"], {"text": t})
    print("verified recovery references", len(GUARD.index.docs), flush=True)
    counts: Counter[str] = Counter()
    checked = 0
    with (
        ProcessPoolExecutor(8, mp_context=mp.get_context("fork")) as pool,
        (out / "issues.jsonl").open("xb") as log,
    ):
        for name in ["train.jsonl", "calibration.jsonl"]:
            if name == "calibration.jsonl":
                require(checked == 100000, "train row count")
            with (bank / name).open("rb") as f:
                while True:
                    jobs = []
                    for j in range(8):
                        data = b"".join(f.readline() for _ in range(1250))
                        if data:
                            jobs.append((out, checked + j, data))
                    if not jobs:
                        break
                    for n, issues in pool.map(batch, jobs):
                        checked += n
                        for i, reason in issues:
                            counts[reason] += 1
                            log.write(canonical_json([i, reason]))
                    log.flush()
                    print("checked", checked, "issues", dict(counts), flush=True)
    require(checked == 100064 and not counts, "native or protected task mismatch")
    receipt = canonical_json(
        dict(
            bank=digest,
            rows=checked,
            reserve_scan=True,
            target=TARGET_PIN,
            native=sha256_file(BINARY),
            issues=0,
        )
    )
    (out / "receipt.json").write_bytes(receipt)
    print("PARITY_COMPLETE", sha256_bytes(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", type=Path)
    parser.add_argument("digest")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.bank, args.digest, args.out)
