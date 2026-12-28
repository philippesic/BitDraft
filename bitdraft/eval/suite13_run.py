from pathlib import Path

import bitdraft.data.isolation as isolation
from bitdraft.data.tokenizer import Tokenizer
from bitdraft.eval.metrics import json_sha256
from bitdraft.eval.suite13 import (
    FIXED,
    INPUT_HASH,
    MODELS,
    TOKENIZER,
    VERIFIER,
    Row,
    execute,
    libraries,
    pins,
    qualification,
    require,
    validate_session,
    verify_files,
)
from bitdraft.eval.suite13_data import DEV_CAPS, build, histories, order, verify_review
from bitdraft.eval.suite13_roster import ROSTER, ROSTER_HASH, SIZES, manifest, roster
from bitdraft.eval.suite13_v2 import expanded_roster
from bitdraft.eval.verifier import verify_sampler
from bitdraft.io import file_ref, read_json, record, sha256_file, string, write_json

STAGES = ("dev", "batch", "public", "repeat", "reference")


def panel(tasks: list[Row], stage: str) -> list[Row]:
    if stage == "repeat":
        chosen: dict[tuple[str, str], Row] = {}
        for t in tasks:
            if t["part"] == "public":
                chosen.setdefault((t["scenario"], t["category"]), t)
        return list(chosen.values())[::-1]
    rows = [t for t in tasks if t["part"] == stage]
    if stage == "dev":
        return sorted(
            [t | dict(cap=cap) for t in rows for cap in DEV_CAPS[t["scenario"]]],
            key=lambda r: order([r["id"], r["cap"]]),
        )
    return rows


def models_for(root: Path, spec: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    expected = pins()
    models = MODELS.copy()
    if spec is not None:
        raw = read_json(spec)
        require(set(raw) == {"prior", "candidate"}, "expected prior and candidate")
        models = {k: MODELS[k] for k in ("target", "stock")}
        for arm in ("prior", "candidate"):
            pin = record(raw[arm])
            name = string(pin["path"])
            require(
                name not in expected or expected[name] == pin["sha256"], "known model pin changed"
            )
            expected[name] = string(pin["sha256"])
            models[arm] = name
    hashes = {k: expected[path] for k, path in models.items()}
    require(
        len(set(hashes.values())) == 4
        and all(sha256_file(root / path) == hashes[k] for k, path in models.items()),
        "model pins or distinctness",
    )
    verify_files(root, [k for k in pins() if k.startswith(FIXED) or k == VERIFIER])
    return models, hashes


def compare_rows(rows: list[Row], target: list[Row], baseline: list[Row], tasks: list[Row]) -> None:
    for row, ref, b1, task in zip(rows, target, baseline, tasks, strict=True):
        require(row["id"] == ref["id"] == b1["id"] == task["id"], "unpaired rows")
        if task["scenario"] != "sampled":
            require(row["signature"] == ref["signature"], f"greedy mismatch {row['id']}")
            require(
                all(row[k] == b1[k] for k in ("proposed", "accepted")),
                f"B1 counts changed {row['id']}",
            )


def stage_rows(
    root: Path,
    out: Path,
    run: Path,
    stage: str,
    spec: Path | None,
    measure: bool,
    *,
    v2: bool = False,
) -> list[Row]:
    require(stage in STAGES and (not spec or stage in ("public", "batch")), "wrong scope")
    require(not v2 or stage != "dev", "DEV is outside candidate validation")
    all_tasks, proof = expanded_roster(root, out, stage) if v2 else (roster(out), {})
    tasks = panel(all_tasks, stage)
    verify_review(root, out / "assembled" if v2 else out)
    models, hashes = models_for(root, spec)
    sampler_dir = (root / "suite13" if v2 else out) / "sampler"
    sampler = qualification(root, sampler_dir)
    dest = run / stage
    receipt = dict(
        stage=stage, models=hashes, roster=ROSTER_HASH, sampler=sampler, inputs=INPUT_HASH
    )
    if v2:
        receipt.update(proof)
    elif measure or spec or "isolation" in read_json(dest / "run.json"):
        receipt["isolation"] = isolation.Clearance().suite(stage)
    binding = json_sha256(receipt) if v2 else None
    if measure and not dest.exists():
        dest.mkdir(parents=True)
        write_json(dest / "run.json", receipt)
    require(read_json(dest / "run.json") == receipt, "stage changed")
    result = []
    b1 = {}
    gpus = set()
    total = 0
    for width in (1, 2, 4, 8) if stage == "batch" else (1,):
        for arm in list(models)[:: -1 if stage == "repeat" or width in (2, 8) else 1]:
            folder = dest / f"b{width}-{arm}"
            if measure and not folder.exists():
                execute(root, folder, arm, models, tasks, width, binding)
            rows = validate_session(root, folder, arm, models, tasks, width, binding)
            gpus.add(string(read_json(folder / "launch.json")["gpu"]))
            if width == 1:
                b1[arm] = rows
            if "target" in b1:
                compare_rows(rows, b1["target"], b1[arm], tasks)
            for t, r in zip(tasks, rows, strict=True):
                result.append(
                    {k: v for k, v in t.items() if k != "tokens"}
                    | r
                    | dict(width=width, stage=stage)
                )
            total += len(rows)
            print("validated", stage, width, arm, total, "requests", flush=True)
    for rows in b1.values():
        compare_rows(rows, b1["target"], rows, tasks)
    require(
        len(gpus) == 1
        and models_for(root, spec) == (models, hashes)
        and qualification(root, sampler_dir) == sampler,
        "hardware or pins changed",
    )
    if v2:
        require(
            expanded_roster(root, out, stage)[1] == proof, "candidate inputs or isolation changed"
        )
    elif "isolation" in receipt:
        require(
            isolation.Clearance().suite(stage) == receipt["isolation"],
            "isolation inventory changed",
        )
    bound = receipt | dict(
        gpu=gpus.pop(),
        rows=json_sha256(result),
        sessions={p.parent.name: sha256_file(p) for p in sorted(dest.glob("*/seal.json"))},
    )
    if measure and not (dest / "complete.json").exists():
        write_json(dest / "complete.json", bound)
    require(read_json(dest / "complete.json") == bound, "result changed")
    return result


def prepare_suite(root: Path, out: Path) -> Row:
    verify_files(root, list(pins()))
    require(not (out / "tasks.json").exists(), "prepared directory already exists")
    sampler = out / "sampler"
    if not sampler.exists():
        spec = dict(
            schema=1,
            device="cuda",
            trials=10000,
            source=file_ref(root / FIXED / "source.patch"),
            target=file_ref(root / MODELS["target"]),
            binary=file_ref(root / VERIFIER),
            libraries=[
                file_ref(lib)
                for lib in libraries(root)
                if not lib.name.startswith(("libmtmd", "libllama-server"))
            ],
        )
        verify_sampler(write_json(out / "sampler.json", spec), sampler)
    sampler_hash = qualification(root, sampler)
    dialogs = histories(root, out, not (out / "histories").exists())
    with Tokenizer(root / TOKENIZER, root / MODELS["target"], out / "tokenize.log") as tok:
        tasks = build(root, out, dialogs, tok)
    require(
        manifest(tasks, out) == read_json(ROSTER) and sha256_file(ROSTER) == ROSTER_HASH,
        "rebuilt suite disagrees with pin",
    )
    review = verify_review(root, out)
    verify_files(root, list(pins()))
    write_json(out / "tasks.json", dict(tasks=tasks), indent=None)
    return dict(roster=ROSTER_HASH, sampler=sampler_hash, review=review, counts=SIZES)
