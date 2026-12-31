from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from glimmer_writer.spec import GLIMMER_TEMPLATE_SHA256
from provenance import FUSED, MANIFEST, RAW, features, pairs, tensor_sha
from sealed_input import PACKAGE, SETTINGS, SYNTH1, locked, regular, require

from assets import TARGET_ID, reviewed, validate, verify
from bitdraft.data.protection import canonical_identity
from bitdraft.io import read_json

HERE = Path(__file__).resolve().parent
ACCEPT = HERE.parent / "acceptance/accept-b1.json"
BINDING = HERE.parent / "fusion-binding/replay.json"


@dataclass(frozen=True)
class Example:
    meta: dict
    raw: torch.Tensor
    tokens: torch.Tensor
    anchors: range
    sealed: torch.Tensor | None


def policy(row, data):
    s = row["stream"]
    src, origin = row["source_row"], s["origin"]
    tokens = s["tokens"]
    p, n = s["prompt_tokens"], len(tokens)
    temp, top_p = origin["temperature"], origin["top_p"]
    require(
        (temp, top_p) in ((0.0, 1.0), (0.7, 0.9))
        and type(origin["seed"]) is int
        and origin["stop_type"] in ("limit", "eos")
        and origin["truncated"] is False
        and origin["target_precision"] == "nvfp4"
        and origin["engine"] == "MuseGlimmerTextModel.sdpa"
        and origin["glimmer_writer_schema"] == "glimmer-bank-writing-v1",
        "unsupported origin",
    )
    require(
        s["schema"] == "token-stream-v1"
        and s["target_sha256"] == TARGET_ID
        and s["template_sha256"] == src["template_sha256"] == GLIMMER_TEMPLATE_SHA256
        and src["thinking"] is s["thinking"]
        and src["reasoning_effort"] == origin["reasoning_effort"]
        and src["input_tokens"] == p
        and row["window_policy"] == "full15"
        and 0 < p < n - 1
        and n <= 2048
        and s["supervised_spans"] == [[p - 1, n - 1]]
        and data["stream"] == tokens
        and tokens[0] == 200000
        and all(type(t) is int and 0 <= t < 202048 for t in tokens)
        and {200001, 200008, 201818}.isdisjoint(tokens[p:])
        and canonical_identity({"tokens": tokens}) == s["tokens_sha256"]
        and canonical_identity({"tokens": tokens[:p]}) == src["token_sha256"],
        "stream or supervision",
    )
    x = data["raw"]
    require(
        x.dtype == torch.bfloat16
        and x.shape == (n, 33280)
        and x.is_contiguous()
        and torch.isfinite(x).all(),
        "raw features",
    )
    if temp == 0:
        validate(row, data)
    return dict(
        mode="sampled_label_agreement" if temp else "greedy_prefix",
        thinking=s["thinking"],
        effort=origin["reasoning_effort"],
        seed=origin["seed"],
        temperature=temp,
        top_p=top_p,
        stop=origin["stop_type"],
        cap=origin["output_cap"],
        prompt=p,
        stored=n - p,
        tokens_sha256=s["tokens_sha256"],
        prompt_sha256=src["token_sha256"],
        raw_sha256=tensor_sha(x),
        synthetic=origin["synthetic"],
    )


def read_row(root, pin, index, limit, sealed=None):
    require(0 <= index < 10000 and 1 <= limit <= 32, "anchor or index bounds")
    with locked(root):
        seal = read_json(verify(regular(root / "complete.json", 16 << 20), pin))
        spec = read_json(regular(root / "specification.json"))
        require(canonical_identity(spec) == seal["run_sha256"], "spec digest")
        settings = spec["settings"].copy()
        require(
            settings.pop("features") == "raw"
            and settings.pop("head") in ("streamed", "resident")
            and canonical_identity(settings) == SETTINGS,
            "raw writer settings",
        )
        for name, expected in ((PACKAGE, TARGET_ID), (PACKAGE + "-assistant", MANIFEST)):
            pkg = spec["packages"][name]
            require(canonical_identity(pkg["files"]) == pkg["sha256"] == expected, "package pin")
        row, data, _, pins = reviewed(root, pin, index)
        meta = policy(row, data)
        require(meta["synthetic"] is spec["inputs"]["fixture"], "fixture flag")
        p = meta["prompt"]
        ids = torch.tensor(data["stream"])
        anchors = range(p, min(p + limit, len(ids) - 1))
        meta.update(index=index, pins=pins, run_sha256=seal["run_sha256"], anchor_limit=limit)
        return Example(meta, data["raw"], ids, anchors, sealed)


def examples(folder=None, pin=None, index=None, limit=32):
    if folder is not None:
        require(pin is not None and index is not None, "reviewed seal and row required")
        return [read_row(folder, pin, index, limit)]
    require(pin is None and index is None and limit == 32, "fixed synthetic schedule")
    raw, fused = pairs()
    proof = json.loads(BINDING.read_text())
    require((proof["raw"], proof["fused"]) == (RAW, FUSED), "paired seals")
    result = []
    for i, evidence in enumerate(proof["rows"]):
        x, y = features(raw, fused, i)
        ex = read_row(SYNTH1 / "raw", RAW, i, limit, y)
        require(
            i == evidence["index"]
            and ex.meta["synthetic"] is True
            and ex.meta["raw_sha256"] == tensor_sha(x) == evidence["raw"]
            and tensor_sha(y) == evidence["fused"],
            "synth1 replay evidence",
        )
        result.append(ex)
    require(len(result) == 4 and len({e.meta["prompt_sha256"] for e in result}) == 4, "fixtures")
    return result
