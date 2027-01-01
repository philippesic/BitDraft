from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from bitdraft.clock import now
from bitdraft.data.protection import canonical_identity
from bitdraft.glimmer.data.codec import (
    ChannelScaleAccumulator,
    decode_fused_int8_g128,
    encode_fused_int8_g128,
)
from bitdraft.glimmer.data.spec import GLIMMER_EOG_IDS
from bitdraft.glimmer.data.template import GlimmerTemplateRenderer, NativeGlimmerTokenizer
from bitdraft.glimmer.data.writer import prepare_glimmer_item
from bitdraft.io import canonical_json, sha256_bytes, sha256_file

from .glimmer_parity import BINARY, TARGET, TARGET_PIN
from .glimmer_review import ROOT, check_pin, require

BANK = ROOT / "qualified"
BANK_PIN = "350516683877203d5bd8dd922eb5b1b3036f18ba48bd86bea17c59eefcde3489"
TAPS = [2, 14, 26, 38, 50]
WIDTH = 6656
CONTEXT = 18432
KEYS = (
    "id",
    "group",
    "category",
    "thinking",
    "sampling",
    "order",
    "role",
    "token_sha256",
    "output_cap",
)
LIB = Path("artifacts/glimmer/serving/consistent/build/bin").resolve()
ENV = {
    "LD_LIBRARY_PATH": str(LIB),
    "GGML_CUDA_DECODE_CONSISTENT": "32",
    "GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV": "8",
    "GGML_CUDA_DC_TILE": "4",
    "GGML_CUDA_NVFP4_EXACT": "0",
    "OMP_NUM_THREADS": "1",
}
Row = dict[str, Any]


@lru_cache(maxsize=1)
def bank_lines() -> tuple[bytes, ...]:
    check_pin(BANK / "manifest.json", BANK_PIN)
    manifest = json.loads((BANK / "manifest.json").read_bytes())
    name = "screen-3000.jsonl"
    data = (BANK / name).read_bytes()
    require(sha256_bytes(data) == manifest["files"][name], "TRAIN screen pin")
    rows = tuple(data.splitlines())
    require(len(rows) == 3000, "TRAIN screen length")
    return rows


def validate(row: Row, source: Row) -> None:
    require(
        row["target"] == TARGET_PIN
        and row["bank"] == BANK_PIN
        and row["schema_capture"] == "unsloth-v1",
        "provenance",
    )
    require(row["role"] == "train" and all(row[k] == source.get(k) for k in KEYS), "bank mismatch")
    require(
        row.get("stage", 0) == source["stage"] and source["ancestry"] == "verified",
        "stage or ancestry",
    )
    require(
        row["architecture"] == "muse-glimmer"
        and row["status"] == "native_capture_complete"
        and row["ftype"] == "NVFP4"
        and row["feature_semantics"] == "zero_based_pre_block_input_all_tokens"
        and row["eog_ids"] == sorted(GLIMMER_EOG_IDS),
        "native schema",
    )
    n = row["prompt_tokens"]
    ids = row["input_tokens"]
    gen = row["generated_tokens"]
    labels = row["greedy_ids"]
    require(
        n == source["input_tokens"]
        and canonical_identity({"tokens": ids[:n]}) == source["token_sha256"],
        "prompt mismatch",
    )
    require(
        ids[n:] == gen and len(gen) <= source["output_cap"] and len(ids) <= CONTEXT, "answer length"
    )
    require(
        row["taps"] == TAPS
        and row["feature_shape"] == [len(ids), WIDTH]
        and row["feature_dtype"] == "float32",
        "taps",
    )
    require(
        row["logit_positions"] == list(range(n - 1, len(ids))) and len(labels) == len(gen) + 1,
        "causal labels",
    )
    require(
        all(type(v) is int and 0 <= v < 202048 for v in ids + labels + [row["next_id"]]),
        "token range",
    )
    require(not set(gen).intersection(row["eog_ids"]), "early EOG")
    stop = row["next_id"] in row["eog_ids"]
    require(
        row["stop_type"] == ("eos" if stop else "limit")
        and (stop or len(gen) == source["output_cap"]),
        "bad stop",
    )
    require(
        row["settings"]
        == dict(
            context=CONTEXT,
            batch=64,
            ubatch=64,
            kv="Q4_0",
            swa_full=False,
            flash_attention="on",
            consistent=32,
            prefill="server-checkpoints-64-4",
            sampling=source.get("sampling", "raw_argmax_lowest_id_tie"),
        ),
        "schedule",
    )
    if not row["sampling"]:
        require(gen + [row["next_id"]] == labels, "greedy mismatch")


def read_row(path: Path, digest: str) -> tuple[tuple[int, ...], int, Tensor, str, str]:
    data = path.read_bytes()
    require(sha256_bytes(data) == digest, "capture digest")
    row = json.loads(data)
    i = row.get("stage", 0) * 1000 + row["order"]
    require(type(i) is int and 0 <= i < 3000, "row order")
    validate(row, json.loads(bank_lines()[i]))
    return unpack(path, row, digest)


def unpack(path: Path, row: Row, digest: str) -> tuple[tuple[int, ...], int, Tensor, str, str]:
    ids = tuple(row["input_tokens"])
    features = torch.empty((len(ids), WIDTH * len(TAPS)), dtype=torch.float32)
    for j, tap in enumerate(TAPS):
        entry = row["int8"][str(tap)]
        require(
            entry["scale_rows"] == row["prompt_tokens"] and 0 <= entry["rel_l2"] < 0.03,
            "tap quality",
        )
        payload = (path.parent / f"{tap}.i8").read_bytes()
        require(sha256_bytes(payload) == row["int8"][str(tap)]["sha256"], "tap digest")
        features[:, j * WIDTH : (j + 1) * WIDTH] = decode_fused_int8_g128(
            payload, expected_tokens=len(ids), expected_hidden=WIDTH
        )
    return ids, row["prompt_tokens"], features, row["id"], digest


def pack(folder: Path, source: Row, provenance: Row, control: bool) -> Row:
    row: Row = json.loads((folder / "raw/capture.json").read_bytes())
    row["stage"] = source["stage"]
    row.update({k: source.get(k) for k in KEYS if k != "output_cap"})
    row.update(
        schema_capture="unsloth-v1",
        target=TARGET_PIN,
        bank=BANK_PIN,
        provenance=provenance,
        int8={},
    )
    validate(row, source)
    require(
        row.get("stage", 0) == source["stage"] and source["ancestry"] == "verified",
        "stage or ancestry",
    )
    require(
        row["architecture"] == "muse-glimmer"
        and row["status"] == "native_capture_complete"
        and row["ftype"] == "NVFP4"
        and row["feature_semantics"] == "zero_based_pre_block_input_all_tokens"
        and row["eog_ids"] == sorted(GLIMMER_EOG_IDS),
        "native schema",
    )
    n = row["prompt_tokens"]
    for tap in TAPS:
        values = np.fromfile(folder / f"raw/layer-{tap}.f32", dtype="<f4").reshape(
            len(row["input_tokens"]), WIDTH
        )
        acc = ChannelScaleAccumulator(WIDTH, stride=1)
        acc.begin_record()
        acc.update_chunk(values[:n])
        acc.end_record()
        scale, _ = acc.finalize(fit_corpus_sha256=source["token_sha256"], target_sha256=TARGET_PIN)
        payload = encode_fused_int8_g128(values, scale)
        recovered = decode_fused_int8_g128(
            payload, expected_tokens=len(values), expected_hidden=WIDTH
        )
        ref = torch.from_numpy(values).bfloat16()
        denom = torch.linalg.vector_norm(ref.float())
        err = float(torch.linalg.vector_norm(recovered.float() - ref.float()) / denom)
        require(0 <= err < 0.03 and float(denom) > 0, "INT8 distortion")
        (folder / f"{tap}.i8").write_bytes(payload)
        entry = dict(sha256=sha256_bytes(payload), rel_l2=err, scale_rows=n)
        if control:
            raw = ref.view(torch.uint16).numpy().tobytes()
            (folder / f"{tap}.bf16").write_bytes(raw)
            entry["bf16"] = sha256_bytes(raw)
        row["int8"][str(tap)] = entry
    buf = canonical_json(row)
    (folder / "row.json").write_bytes(buf)
    digest = sha256_bytes(buf)
    (folder / "row.sha256").write_text(digest + "\n")
    unpack(folder / "row.json", row, digest)
    shutil.rmtree(folder / "raw")
    return row


def seal(
    folder: Path, dest: Path, source: Row, provenance: Row, i: int, total: int, elapsed: float
) -> None:
    tick = now()
    row = pack(folder, source, provenance, i < 8)
    require(row["id"] == source["id"], "row mismatch")
    folder.rename(dest)
    count = len(row["generated_tokens"])
    error = max(e["rel_l2"] for e in row["int8"].values())
    free = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        ).strip()
    )
    print(
        f"sealed={i + 1} tokens={total} prompt={row['prompt_tokens']} out={count} sampled={bool(row['sampling'])} stop={row['stop_type']} seconds={elapsed:.3f} tps={count / elapsed:.2f} pack={now() - tick:.3f} err={error:.5f} free={free}",
        flush=True,
    )
    require(free >= 128, "VRAM guard")


def generate(root: Path, binary: Path, start: int, end: int) -> None:
    require(0 <= start < end <= 3000, "bank range")
    lines = bank_lines()
    check_pin(TARGET, TARGET_PIN)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    provenance = dict(
        helper=sha256_file(binary),
        libraries={p.name: sha256_file(p) for p in LIB.glob("lib*.so")},
        settings=ENV,
    )
    with (
        (root / "native.log").open("ab") as log,
        NativeGlimmerTokenizer(
            BINARY, TARGET, root / f"tokenize-{start}.log", GlimmerTemplateRenderer()
        ) as tokenizer,
        subprocess.Popen(
            [str(binary), str(TARGET), str(CONTEXT), "screen"],
            env={**os.environ, **ENV},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        ) as proc,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        assert proc.stdout and proc.stdin
        ready = json.loads(proc.stdout.readline())
        require(ready["ready"] and ready["taps"] == TAPS, "capture not ready")
        print(ready, flush=True)
        pending: Future[None] | None = None
        total = 0
        for i in range(start, end):
            dest = root / f"{i:06d}"
            source = json.loads(lines[i])
            require(
                source["stage"] * 1000 + source["order"] == i and not dest.exists(),
                "order/overwrite",
            )
            require(shutil.disk_usage(root).free > 80 * 2**30, "disk guard")
            item = prepare_glimmer_item(source, tokenizer, 0)
            folder = Path(tempfile.mkdtemp(prefix=f".{i:06d}-", dir=root))
            req = dict(
                tokens=list(item.prompt),
                output_cap=item.cap,
                output=str(folder / "raw"),
                feature_dtype="float32",
                sampling=source.get("sampling"),
            )
            tick = now()
            proc.stdin.write(canonical_json(req))
            proc.stdin.flush()
            response = json.loads(proc.stdout.readline())
            elapsed = now() - tick
            require(
                response["status"] == "complete" and response["output"] == req["output"],
                "capture failed",
            )
            if pending is not None:
                pending.result()
            total += int(response["generated_tokens"])
            pending = pool.submit(seal, folder, dest, source, provenance, i, total, elapsed)
        if pending is not None:
            pending.result()
        proc.stdin.close()
        require(proc.wait(timeout=45) == 0, "native shutdown")
    print("CAPTURE PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    generate(args.root, args.binary, args.start, args.end)
