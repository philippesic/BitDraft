from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

from bitdraft.data.protection import canonical_identity
from bitdraft.glimmer.data.spec import GLIMMER_REASONING_EFFORTS, GLIMMER_TEMPLATE_SHA256
from bitdraft.glimmer.data.template import GlimmerTemplateRenderer, reasoning_effort_for_row
from bitdraft.io import canonical_json, sha256_bytes, sha256_file

BANK = Path("artifacts/recovery/bank/provisional-500k")
MODEL = Path("artifacts/glimmer-production/Muse-Glimmer-1.5-30B-NVFP4")
TRAIN = "df160b4a5eed689e20027448f20a166b80ff8b58cd4eb2a60e3caa28cd466b4f"
TOKENIZER = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"


@cache
def backend() -> tuple[GlimmerTemplateRenderer, Any]:
    lib = importlib.import_module("tokenizers")
    path = MODEL / "tokenizer.json"
    if lib.__version__ != "0.23.3" or sha256_file(path) != TOKENIZER:
        raise ValueError("unexpected tokenizer")
    tok = lib.Tokenizer.from_file(str(path))
    if tok.truncation or tok.padding or tok.get_vocab_size() != 202048:
        raise ValueError("tokenizer configuration")
    return GlimmerTemplateRenderer(), tok


def encode(row: dict[str, Any]) -> tuple[int, str, str]:
    renderer, tok = backend()
    effort = reasoning_effort_for_row(row)
    text = renderer.render(row["messages"], row["tools"], reasoning_effort=effort)
    strength = re.findall(r"reasoning strength:\s*(\d+)", text.split("<|eot|>", 1)[0], re.I)
    if strength != [str(GLIMMER_REASONING_EFFORTS[effort])] or not text.endswith(
        "<|eot|><|start|>assistant"
    ):
        raise ValueError("template controls")
    ids = tok.encode(text, add_special_tokens=False).ids
    controls = [t for t in ids if t >= 200000]
    if (
        controls[:4] != [200000, 200022, 200023, 200008]
        or controls[-2:] != [200008, 200022]
        or len(controls) < 8
        or (len(controls) - 2) % 3
        or any(
            controls[i : i + 2] != [200022, 200023] or controls[i + 2] not in (200007, 200008)
            for i in range(1, len(controls) - 2, 3)
        )
        or tok.decode(ids, skip_special_tokens=False) != text
    ):
        raise ValueError("token roundtrip or controls")
    return len(ids), sha256_bytes(text.encode()), canonical_identity({"tokens": ids})


def tokenize_stage(i: int) -> tuple[str, bytes]:
    backend()
    data = (BANK / "stages" / f"stage-{i:03d}.jsonl").read_bytes()
    lines = data.splitlines()
    if len(lines) != 1000:
        raise ValueError("incomplete stage")
    outputs = []
    for line in lines:
        row = json.loads(line)
        try:
            n, h, t = encode(row)
        except (ValueError, TypeError, KeyError) as error:
            n, h, t = 0, type(error).__name__, ""
        outputs.append(canonical_json([row["id"], n, h, t]))
    return sha256_bytes(data), b"".join(outputs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out / "tokens.jsonl"
    full = hashlib.sha256()
    with (
        (BANK / "train.jsonl").open("rb") as train,
        out.open("xb") as sink,
        ProcessPoolExecutor(args.workers) as pool,
    ):
        for i, (digest, rows) in enumerate(pool.map(tokenize_stage, range(500)), 1):
            chunk = b"".join(train.readline() for _ in range(1000))
            if sha256_bytes(chunk) != digest:
                raise ValueError("stage differs from training bank")
            full.update(chunk)
            sink.write(rows)
            if i % 10 == 0:
                print(f"rendered={i * 1000}", flush=True)
        if train.read(1) or full.hexdigest() != TRAIN:
            raise ValueError("bank changed")
    receipt = {
        "tokens": sha256_file(out),
        "train": TRAIN,
        "tokenizer": TOKENIZER,
        "template": GLIMMER_TEMPLATE_SHA256,
    }
    (args.out / "receipt.json").write_bytes(canonical_json(receipt))
    print("TOKEN_SCAN_COMPLETE", receipt)


if __name__ == "__main__":
    main()
