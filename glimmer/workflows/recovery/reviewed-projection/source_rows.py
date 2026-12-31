from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import reviewed_input as reader
import torch
from inputs_screen import Example
from provenance import tensor_sha
from safetensors.torch import load
from sealed_input import regular, require

from bitdraft.data.protection import canonical_identity
from bitdraft.io import canonical_json, integer, parse_json, read_json, sha256_bytes

HERE = Path(__file__).resolve().parent
SHORT_REF = HERE.parent / "projection-screen/synth1.json"
MODES = ("greedy_prefix", "sampled_label_agreement")
LIMIT = 32


def example(row: reader.RawRow, synthetic: bool, limit: int = LIMIT) -> Example:
    m = row.meta
    p, n = integer(m["prompt"]), len(row.tokens)
    require(0 < p < n - 1 and n <= 4096 and m["stored"] == n - p, "ineligible length")
    require(
        m["synthetic"] is synthetic
        and m["purpose"] == "offline diagnostics only"
        and m["isolation_certified"] is m["training_approved"] is False
        and m["upstream_gaps"]
        and m["target_sha256"] == reader.inputs.TARGET
        and m["target_precision"] == "nvfp4"
        and m["settings_sha256"] == reader.RAW_RESIDENT
        and (m["features"], m["head"]) == ("raw", "resident")
        and tuple(m["hf_outputs"]) == (1, 13, 25, 37, 49)
        and (m["mode"], m["temperature"], m["top_p"])
        in ((MODES[0], 0.0, 1.0), (MODES[1], 0.7, 0.9))
        and type(m["seed"]) is int
        and (
            (m["stop"] == "eos" and m["terminal_id"] in (200001, 200008) and n - p < m["cap"])
            or (m["stop"] == "limit" and m["terminal_id"] is None and n - p == m["cap"])
        ),
        "unsupported provenance or policy",
    )
    ids = row.tokens.tolist()
    require(
        row.tokens.device.type == "cpu"
        and row.tokens.dtype == torch.int64
        and row.tokens.shape == (n,)
        and ids[0] == 200000
        and all(0 <= t < 202048 for t in ids)
        and {200001, 200008, 201818}.isdisjoint(ids[p:])
        and canonical_identity(dict(tokens=ids)) == m["tokens_sha256"]
        and canonical_identity(dict(tokens=ids[:p])) == m["prompt_sha256"],
        "token identity",
    )
    x = row.raw
    require(
        x.device.type == "cpu"
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape == (n, 33280)
        and tensor_sha(x) == m["raw_sha256"]
        and all(torch.isfinite(block).all() for block in x.split(128)),
        "tap identity",
    )
    anchors = row.anchors(limit)
    require(anchors == range(p, min(n - 1, p + limit)), "anchor range")
    return Example(m | dict(anchor_limit=limit), x, row.tokens, anchors, None)


def plan_rows(rows, pins: reader.Pins, synthetic: bool, limit: int = LIMIT) -> list[dict]:
    from geometry import alignment

    plan = []
    with closing(rows):
        for i, row in zip(range(pins.first, pins.first + pins.count), rows, strict=True):
            ex = example(row, synthetic, limit)
            require(
                row.meta["index"] == i and row.meta["pins"] == asdict(pins), "row order or pins"
            )
            plan.append(dict(meta=ex.meta, alignment=alignment(ex)))
    return plan


def reviewed_plan(name: str, review: str, pins: reader.Pins, limit: int = LIMIT) -> list[dict]:
    require(pins.count <= 2, "pilot bound")
    return plan_rows(reader.iter_reviewed(name, review, pins), pins, False, limit)


def reopen(root: Path, entry: dict, synthetic: bool) -> Example:
    m = entry["meta"]
    pins = reader.Pins(**m["pins"])
    i = integer(m["index"])
    require(pins.first <= i < pins.first + pins.count, "range")
    with reader.store.locked(root, False):
        done = regular(root / "complete.json", 16 << 20).read_bytes()
        require(sha256_bytes(done) == pins.complete, "completion changed")
        seal = parse_json(done.decode())
        spec = read_json(regular(root / "specification.json"))
        require(
            seal["run_sha256"] == canonical_identity(spec) == m["run_sha256"]
            and spec["inputs"]["fixture"] is synthetic
            and all(
                spec["inputs"][k] == v
                for k, v in (pins.upstream | dict(first=pins.first, count=pins.count)).items()
            )
            and canonical_identity(spec["settings"]) == reader.RAW_RESIDENT,
            "run binding",
        )
        folder = root / "rows" / f"{i:05d}"
        require(folder.resolve() == folder, "redirected row")
        files = seal["rows"][i - pins.first]
        require(files["index"] == i, "ordinal")
        record, capture = files["files"]
        require(
            record["path"] == "record.json" and capture["path"] == "capture.safetensors", "paths"
        )
        payload = regular(folder / capture["path"], 270 << 20).read_bytes()
        doc = regular(folder / record["path"], 16 << 20).read_bytes()
        require(
            sha256_bytes(doc) == record["sha256"] == m["record_sha256"]
            and sha256_bytes(payload) == capture["sha256"] == m["capture_sha256"],
            "row binding",
        )
        saved = parse_json(doc.decode())
        stream = saved["stream_row"]["stream"]
        require(
            stream["supervised_spans"] == [[m["prompt"] - 1, m["prompt"] + m["stored"] - 1]]
            and stream["tokens_sha256"] == m["tokens_sha256"]
            and saved["raw_sha256"] == m["raw_sha256"]
            and saved["logits_sha256"] == m["logits_sha256"]
            and saved["stream_row"]["id"] == m["id"]
            and stream["origin"]["synthetic"] is synthetic
            and (
                stream["origin"]["temperature"],
                stream["origin"]["top_p"],
                stream["origin"]["seed"],
            )
            == (m["temperature"], m["top_p"], m["seed"]),
            "stream binding",
        )
    tensors = load(payload)
    ex = example(reader.RawRow(tensors["raw"], tensors["tokens"], m), synthetic, m["anchor_limit"])
    require(canonical_json(ex.meta) == canonical_json(m), "metadata drift")
    return ex
