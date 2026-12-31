from __future__ import annotations

import re
import sys
from dataclasses import asdict
from pathlib import Path

import reviewed_input as reader
import screen
import torch
import upstream
from prepare import MIXED
from replay import PLAN_PIN, code, diagnose
from sealed_input import require
from source_rows import HERE, MODES, SHORT_REF, reopen, reviewed_plan
from verify import check_row

from assets import digest, load, log, packages
from bitdraft.io import canonical_json, parse_json, read_json, sha256_bytes


def bind_reviewed(name: str, review: str, pins: reader.Pins, limit: int = 32) -> bytes:
    rows = reviewed_plan(name, review, pins, limit)
    return canonical_json(
        dict(name=name, review=review, pins=asdict(pins), rows=rows, synthetic=False)
    )


def open_request(payload: bytes, expected: str, *, fixture: bool):
    require(
        __debug__ and len(payload) <= 1 << 20 and sha256_bytes(payload) == expected, "plan digest"
    )
    doc = parse_json(payload.decode())
    require(doc["synthetic"] is fixture and canonical_json(doc) == payload, "plan type")
    name = doc["name"]
    pins = reader.Pins(**doc["pins"])
    if fixture:
        require(
            name == "mixed01" and pins == MIXED and doc["review"] == "fixture", "fixed rehearsal"
        )
        root = reader.WRITER / "synthetic" / name
        count = 2
    else:
        for component in (name, doc["review"]):
            require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", component), "plain local name")
        require(pins.count <= 2, "pilot bound")
        root = reader.WRITER / "runs" / name
        count = pins.count
    examples = []
    for i, entry in zip(range(pins.first, pins.first + count), doc["rows"], strict=True):
        require(entry["meta"]["pins"] == asdict(pins) and entry["meta"]["index"] == i, "binding")
        examples.append(reopen(root, entry, fixture))
    return doc, examples


@torch.inference_mode()
def _evaluate(payload, expected, *, fixture):
    doc, examples = open_request(payload, expected, fixture=fixture)
    require(
        torch.get_num_threads() <= 2
        and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5080"
        and torch.cuda.mem_get_info()[0] >= 13 * 2**30
        and int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        >= 14 * 2**20,
        "resources",
    )
    target = read_json(SHORT_REF)
    pins = packages()
    require(pins == target["packages"], "package mismatch")
    model, embedding, head = load(torch.cat([ex.tokens for ex in examples]))
    weights, hashes = screen.operands(model.fc)
    require(
        hashes == target["bf16_operands"]
        and not model.training
        and len(model.layers) == 5
        and all(
            l.self_attn.sliding_window == 2048 and not l.self_attn.is_causal for l in model.layers
        )
        and upstream._draft_value(model.config, "output_multiplier", 1.0) == 1.0
        and upstream._draft_value(model.config, "final_logit_softcapping") is None
        and model.config.max_position_embeddings >= 4110,
        "model settings",
    )
    result = dict(
        schema="bounded-projection-pilot-v1",
        plan=doc,
        plan_sha256=expected,
        synthetic=fixture,
        training_approved=False,
        isolation_certified=False,
        purpose="offline diagnostics only",
        packages=pins,
        bf16_operands=hashes,
        original=screen.ORIGINAL_PIN,
        q4_k=screen.Q4_PIN,
        code=code() | {name: digest(HERE / name) for name in ("pilot.py", "pilot", "verify.py")},
        batch=1,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        reference=digest(SHORT_REF),
        mask="abs(q-k)<2048",
        sensitivity="abs(q-k)<=2048",
        reports={mode: [] for mode in MODES},
    )
    start = 0
    for i, (entry, ex) in enumerate(zip(doc["rows"], examples, strict=True)):
        end = start + len(ex.tokens)
        report = diagnose(ex, model, embedding[start:end], embedding[-1:], head, weights)
        report["alignment"] = entry["alignment"]
        check_row(ex, report)
        result["reports"][ex.meta["mode"]].append(report)
        start = end
        log("pilot_rows=" + str(i + 1), report["counts"])
    require(start + 1 == len(embedding), "embedding schedule")
    torch.cuda.synchronize()
    result["peak_cuda_mib"] = torch.cuda.max_memory_allocated() // 2**20
    return result


def score_reviewed(payload: bytes, expected: str) -> dict:
    return _evaluate(payload, expected, fixture=False)


def rehearsal():
    require(digest(HERE / "plan.json") == PLAN_PIN, "fixture binding")
    rows = read_json(HERE / "plan.json")["mixed01"][:2]
    return canonical_json(
        dict(name="mixed01", review="fixture", pins=asdict(MIXED), rows=rows, synthetic=True)
    )


def main(action, name):
    require(re.fullmatch("[a-zA-Z0-9_-]+", name), "local output")
    path = HERE / (name + ".json")
    payload = rehearsal()
    pin = sha256_bytes(payload)
    reference = HERE / "synth01.json"
    require(
        digest(reference) == "a66dcaa13f375ee6020c66bc1021f49ace86f1817a661abae5f6e09c5496b852",
        "receipt",
    )
    if action == "test":
        for fixture, expected in [(False, pin), (True, "0" * 64)]:
            try:
                open_request(payload, expected, fixture=fixture)
            except ValueError:
                continue
            raise AssertionError("accepted fixture as real or wrong digest")
        _, examples = open_request(payload, pin, fixture=True)
        require(
            [len(ex.tokens) for ex in examples] == [2077, 4096] and not torch.cuda.is_initialized(),
            "fixture plan",
        )
        print("CPU plan and negative controls passed", pin)
        return
    if action == "replay":
        require(not path.exists(), "fresh output")
        report = _evaluate(payload, pin, fixture=True)
    else:
        require(action == "verify", "action")
        report = read_json(path)
        require(
            report["plan_sha256"] == pin
            and canonical_json(report["plan"]) == payload
            and report["synthetic"] is True,
            "replay binding",
        )
        for file, sha in report["code"].items():
            require(sha == digest(HERE / file), "code pin")
    ref = read_json(reference)["suites"]["mixed01"]
    require(report["reports"] == {k: ref[k][:1] for k in MODES}, "pilot mismatch")
    if action == "replay":
        with path.open("xb") as out:
            out.write(canonical_json(report))
    print("matched two-row pilot", digest(path))


if __name__ == "__main__":
    main(*sys.argv[1:])
