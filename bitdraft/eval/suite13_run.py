import re
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import bitdraft.data.isolation as isolation
from bitdraft.data.protection import has_heldout_record_identity
from bitdraft.data.tokenizer import Tokenizer
from bitdraft.eval.metrics import json_sha256
from bitdraft.eval.suite13 import (
    BINS,
    DEFAULT_WITNESS,
    ENV,
    FIXED,
    INPUT_HASH,
    MODELS,
    TOKENIZER,
    VERIFIER,
    Row,
    RuntimeBundle,
    check_no_p1f0,
    execute,
    gguf_witness,
    libraries,
    load_runtime_manifest,
    pins,
    qualification,
    require,
    runtime_env_matrix,
    validate_runtime_env,
    validate_session,
    verify_files,
    verify_runtime_files,
)
from bitdraft.eval.suite13_data import DEV_CAPS, build, histories, order, verify_review
from bitdraft.eval.suite13_roster import ROSTER, ROSTER_HASH, SIZES, manifest, roster
from bitdraft.eval.suite13_v2 import expanded_roster
from bitdraft.eval.verifier import verify_sampler
from bitdraft.io import file_ref, integer, read_json, record, sha256_file, string, write_json

STAGES = ("dev", "batch", "public", "repeat", "reference")
RELEASE5_SCHEMA = "bitdraft-1.3-nvfp4-release-v2"
RELEASE5_ARMS = ("target", "stock", "higher_precision", "one_bit_competitor", "bitdraft")
ARM_WITNESSES: dict[str, tuple[str, ...]] = {
    "target": ("none",),
    "stock": ("dflash",),
    "higher_precision": ("dflash",),
    "one_bit_competitor": ("dflash", "w1m", "wsp"),
    "bitdraft": ("w1m", "wsp"),
}
PUBLIC5_ORDERS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),
    (2, 4, 1, 0, 3),
    (3, 0, 4, 2, 1),
    (1, 3, 0, 4, 2),
    (4, 2, 3, 1, 0),
)
HEX64 = re.compile(r"^[a-f0-9]{64}$")
RUNTIME_KEYS = frozenset(
    {
        "inputs",
        "source",
        "server",
        "verifier",
        "libraries",
        "env",
        "consistent",
        "context",
        "depth",
        "shortlist_request_rows",
        "kv_type",
        "speculation",
    }
)
MANIFEST_RUNTIME_REQUIRED = RUNTIME_KEYS | {"manifest"}
MANIFEST_RUNTIME_OPTIONAL = frozenset({"sampler"})
ARM_KEYS = frozenset({"path", "sha256", "format", "witness", "shortlist", "training"})
TRAINING_REQUIRED = frozenset(
    {"mode", "teacher_sha256", "corpus_sha256", "precision_class", "training_run"}
)
TRAINING_OPTIONAL = frozenset({"parent_model_sha256"})
_ACTIVE_RUNTIME: ContextVar[Path | None] = ContextVar("_ACTIVE_RUNTIME", default=None)


@contextmanager
def runtime_scope(runtime: Path | None) -> Iterator[None]:
    token = _ACTIVE_RUNTIME.set(runtime)
    try:
        yield
    finally:
        _ACTIVE_RUNTIME.reset(token)


@dataclass(frozen=True)
class ReleasePlan:
    models: dict[str, str]
    hashes: dict[str, str]
    witnesses: dict[str, str | None]
    shortlists: dict[str, str | None]
    shortlist_hashes: dict[str, str | None]
    five_way: bool
    manifest_sha256: str | None = None
    manifest: Row | None = None
    runtime: RuntimeBundle | None = None


def _hex64(value: object, reason: str) -> str:
    text = string(value)
    require(bool(HEX64.fullmatch(text)), reason)
    return text


def _relative_under_root(root: Path, raw_path: object, reason: str) -> tuple[str, Path]:
    text = string(raw_path)
    candidate_path = Path(text)
    require(not candidate_path.is_absolute(), reason)
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate_path).resolve()
    require(resolved.is_relative_to(resolved_root), reason)
    return resolved.relative_to(resolved_root).as_posix(), resolved


def _runtime_pin(
    raw: object, expected_path: str, expected_hash: str, root: Path, reason: str
) -> Row:
    pin = record(raw)
    require(set(pin) == {"path", "sha256"}, reason)
    path = string(pin["path"])
    digest = _hex64(pin["sha256"], reason)
    require(path == expected_path and digest == expected_hash, reason)
    require(sha256_file(root / path) == digest, reason)
    return dict(path=path, sha256=digest)


def _manifest_bound_pin(
    raw: object, expected_path: Path, expected_hash: str, root: Path, reason: str
) -> Row:
    pin = record(raw)
    require(set(pin) == {"path", "sha256"}, reason)
    rel, resolved = _relative_under_root(root, pin["path"], reason)
    digest = _hex64(pin["sha256"], reason)
    require(resolved == expected_path and digest == expected_hash, reason)
    require(sha256_file(resolved) == digest, reason)
    return dict(path=rel, sha256=digest)


def _parse_manifest_runtime_env(raw_env: object) -> dict[str, dict[str, str]]:
    expected = runtime_env_matrix()
    if raw_env == "qualified":
        return expected
    env_obj = record(raw_env)
    if any(key.startswith("BITDRAFT_") for key in env_obj):
        flat = {k: v for k, v in env_obj.items() if isinstance(v, str)}
        check_no_p1f0(flat)
        raise ValueError("runtime manifest requires qualified runtime env")
    require(
        set(env_obj) == {"single", "batch_target", "batch_draft"},
        "runtime environment mismatch",
    )
    for regime, width, speculative in (
        ("single", 1, True),
        ("batch_target", 2, False),
        ("batch_draft", 2, True),
    ):
        sub_raw = record(env_obj[regime])
        require(
            all(isinstance(v, str) for v in sub_raw.values()),
            f"invalid runtime env value in {regime}",
        )
        validate_runtime_env(
            {k: str(v) for k, v in sub_raw.items()}, width, speculative=speculative
        )
    return expected


def _parse_manifest_runtime(
    root: Path, rt: Row, runtime_override: Path | None
) -> tuple[RuntimeBundle, Row]:
    require(
        MANIFEST_RUNTIME_REQUIRED
        <= set(rt)
        <= (MANIFEST_RUNTIME_REQUIRED | MANIFEST_RUNTIME_OPTIONAL),
        "incomplete or unexpected runtime pins",
    )
    require(rt["inputs"] == INPUT_HASH, "runtime inputs hash mismatch")
    manifest_pin = record(rt["manifest"])
    require(set(manifest_pin) == {"path", "sha256"}, "invalid runtime manifest pin")
    manifest_rel, manifest_resolved = _relative_under_root(
        root, manifest_pin["path"], "invalid runtime manifest path"
    )
    manifest_hash = _hex64(manifest_pin["sha256"], "invalid runtime manifest sha256")
    if runtime_override is not None:
        require(
            runtime_override.resolve() == manifest_resolved,
            "--runtime disagrees with release manifest",
        )
    sampler_rel: str | None = None
    sampler_hash: str | None = None
    sampler_dir: Path | None = None
    if rt.get("sampler") is not None:
        sampler_pin = record(rt["sampler"])
        require(set(sampler_pin) == {"path", "sha256"}, "invalid runtime sampler pin")
        sampler_rel, sampler_resolved = _relative_under_root(
            root, sampler_pin["path"], "invalid runtime sampler path"
        )
        require(
            sampler_resolved.name == "result.json",
            "runtime sampler pin must reference result.json",
        )
        sampler_hash = _hex64(sampler_pin["sha256"], "invalid runtime sampler sha256")
        sampler_dir = sampler_resolved.parent
    bundle = load_runtime_manifest(manifest_resolved, sampler_dir=sampler_dir)
    require(bundle.manifest_sha256 == manifest_hash, "runtime manifest sha256 mismatch")
    source_pin = _manifest_bound_pin(
        rt["source"],
        bundle.source_bundle,
        bundle.source_bundle_sha256,
        root,
        "runtime source pin mismatch",
    )
    server_pin = _manifest_bound_pin(
        rt["server"],
        bundle.server,
        bundle.server_sha256,
        root,
        "runtime server pin mismatch",
    )
    verifier_pin = _manifest_bound_pin(
        rt["verifier"],
        bundle.verifier,
        bundle.verifier_sha256,
        root,
        "runtime verifier pin mismatch",
    )
    raw_libs = record(rt["libraries"])
    libs_by_resolved: dict[Path, str] = {}
    libs_record: dict[str, str] = {}
    for raw_path, raw_digest in raw_libs.items():
        rel, resolved = _relative_under_root(root, raw_path, "invalid runtime library path")
        digest = _hex64(raw_digest, "invalid library hash")
        require(resolved not in libs_by_resolved, "duplicate runtime library pin")
        libs_by_resolved[resolved] = digest
        libs_record[rel] = digest
    require(libs_by_resolved == dict(bundle.libraries), "runtime libraries pin mismatch")
    for lib_path, lib_hash in libs_by_resolved.items():
        require(sha256_file(lib_path) == lib_hash, f"runtime pin failed: {lib_path.name}")
    env_record = _parse_manifest_runtime_env(rt["env"])
    require(
        integer(rt["consistent"]) == 32
        and integer(rt["context"]) == 32768
        and integer(rt["depth"]) == 3
        and integer(rt["shortlist_request_rows"]) == 2048
        and string(rt["kv_type"]) == "f16"
        and string(rt["speculation"]) == "draft-dflash",
        "runtime serving policy mismatch",
    )
    verified_sampler_sha = qualification(root, bundle.sampler_dir, runtime=bundle)
    if sampler_hash is not None:
        require(verified_sampler_sha == sampler_hash, "runtime sampler pin mismatch")
    sampler_result_path = (bundle.sampler_dir / "result.json").resolve()
    resolved_root = root.resolve()
    sampler_display = (
        sampler_rel
        if sampler_rel is not None
        else sampler_result_path.relative_to(resolved_root).as_posix()
        if sampler_result_path.is_relative_to(resolved_root)
        else str(sampler_result_path)
    )
    runtime_record: Row = dict(
        inputs=INPUT_HASH,
        manifest=dict(path=manifest_rel, sha256=bundle.manifest_sha256),
        source_commit=bundle.source_commit,
        sampler=dict(path=sampler_display, sha256=verified_sampler_sha),
        source=source_pin,
        server=server_pin,
        verifier=verifier_pin,
        libraries=libs_record,
        env=env_record,
        consistent=32,
        context=32768,
        depth=3,
        shortlist_request_rows=2048,
        kv_type="f16",
        speculation="draft-dflash",
    )
    return bundle, runtime_record


def panel(tasks: list[Row], stage: str) -> list[Row]:
    part = "public" if stage == "repeat" else stage
    rows = [t for t in tasks if t["part"] == part]
    require(not any(map(has_heldout_record_identity, rows)), "protected suite identity")
    if stage == "repeat":
        chosen: dict[tuple[str, str], Row] = {}
        for t in rows:
            chosen.setdefault((t["scenario"], t["category"]), t)
        return list(chosen.values())[::-1]
    if stage == "dev":
        return sorted(
            [t | dict(cap=cap) for t in rows for cap in DEV_CAPS[t["scenario"]]],
            key=lambda r: order([r["id"], r["cap"]]),
        )
    return rows


def schedule_blocks(
    tasks: list[Row], arms: list[str], stage: str, *, five_way: bool
) -> list[tuple[int, int | None, list[Row], list[str]]]:
    if not five_way:
        return [
            (width, None, tasks, list(arms)[:: -1 if stage == "repeat" or width in (2, 8) else 1])
            for width in ((1, 2, 4, 8) if stage == "batch" else (1,))
        ]
    require(len(arms) == 5, "five-model schedule requires five arms")
    if stage == "public":
        ordered = sorted(
            tasks,
            key=lambda t: (
                string(t["scenario"]),
                string(t["family"]),
                string(t["category"]),
                integer(t["seed"]),
                order(["block", t["id"]]),
            ),
        )
        buckets: list[list[Row]] = [[] for _ in range(5)]
        for index, task in enumerate(ordered):
            buckets[index % 5].append(task)
        return [
            (
                1,
                group,
                sorted(bucket, key=lambda t: order(["run", t["id"]])),
                [arms[i] for i in perm],
            )
            for group, (bucket, perm) in enumerate(zip(buckets, PUBLIC5_ORDERS, strict=True))
        ]
    require(stage == "batch" and len(tasks) == 32, "five-model batch requires 32 tasks")
    ordered = sorted(
        tasks,
        key=lambda t: (string(t["scenario"]), string(t["category"]), order(["block", t["id"]])),
    )
    halves = [
        sorted(ordered[0::2], key=lambda t: order(["run", t["id"]])),
        sorted(ordered[1::2], key=lambda t: order(["run", t["id"]])),
    ]
    require(len(halves[0]) == 16 and len(halves[1]) == 16, "unbalanced batch halves")
    blocks: list[tuple[int, int | None, list[Row], list[str]]] = []
    for shift, width in enumerate((1, 2, 4, 8)):
        forward = arms[shift:] + arms[:shift]
        blocks.append((width, 0, halves[0], list(forward)))
        blocks.append((width, 1, halves[1], list(reversed(forward))))
    return blocks


def _parse_release_v2(
    root: Path,
    spec: Path,
    raw: Row,
    expected: dict[str, str],
    *,
    runtime_override: Path | None = None,
) -> ReleasePlan:
    require(raw.get("schema") == RELEASE5_SCHEMA, "unsupported release manifest schema")
    require(set(raw) == {"schema", "runtime", "arms"}, "unexpected release manifest fields")
    rt = record(raw["runtime"])
    bundle: RuntimeBundle | None = None
    if "manifest" in rt:
        bundle, runtime_record = _parse_manifest_runtime(root, rt, runtime_override)
    else:
        require(
            runtime_override is None,
            "release manifest pins legacy runtime; add runtime.manifest to use --runtime",
        )
        require(set(rt) == RUNTIME_KEYS, "incomplete or unexpected runtime pins")
        require(rt["inputs"] == INPUT_HASH, "runtime inputs hash mismatch")
        pinned_libs = {k: v for k, v in expected.items() if k.startswith(BINS + "lib")}
        raw_libs = record(rt["libraries"])
        require(
            {k: _hex64(v, "invalid library hash") for k, v in raw_libs.items()} == pinned_libs,
            "runtime libraries pin mismatch",
        )
        for lib_path, lib_hash in pinned_libs.items():
            require(sha256_file(root / lib_path) == lib_hash, f"runtime pin failed: {lib_path}")
        runtime_record = dict(
            inputs=INPUT_HASH,
            source=_runtime_pin(
                rt["source"],
                FIXED + "source.patch",
                expected[FIXED + "source.patch"],
                root,
                "runtime source pin mismatch",
            ),
            server=_runtime_pin(
                rt["server"],
                BINS + "llama-server",
                expected[BINS + "llama-server"],
                root,
                "runtime server pin mismatch",
            ),
            verifier=_runtime_pin(
                rt["verifier"], VERIFIER, expected[VERIFIER], root, "runtime verifier pin mismatch"
            ),
            libraries=pinned_libs,
            env=ENV,
            consistent=32,
            context=32768,
            depth=3,
            shortlist_request_rows=2048,
            kv_type="f16",
            speculation="draft-dflash",
        )
        require(
            record(rt["env"]) == ENV
            and integer(rt["consistent"]) == 32
            and integer(rt["context"]) == 32768
            and integer(rt["depth"]) == 3
            and integer(rt["shortlist_request_rows"]) == 2048
            and string(rt["kv_type"]) == "f16"
            and string(rt["speculation"]) == "draft-dflash",
            "runtime serving policy mismatch",
        )
    arms_raw = record(raw["arms"])
    require(set(arms_raw) == set(RELEASE5_ARMS), "expected all five approved release arms")
    models: dict[str, str] = {}
    hashes: dict[str, str] = {}
    witnesses: dict[str, str | None] = {}
    shortlists: dict[str, str | None] = {}
    shortlist_hashes: dict[str, str | None] = {}
    arms_meta: Row = {}
    corpora: set[str] = set()
    runs: set[str] = set()
    parents: dict[str, str] = {}
    for arm in RELEASE5_ARMS:
        entry = record(arms_raw[arm])
        require(set(entry) == ARM_KEYS, f"unexpected fields for arm {arm}")
        path, resolved_model = _relative_under_root(
            root, entry["path"], f"invalid model path for {arm}"
        )
        digest = _hex64(entry["sha256"], f"invalid model sha256 for {arm}")
        fmt = string(entry["format"]).strip()
        require(bool(fmt), f"missing format for {arm}")
        witness = string(entry["witness"])
        if arm == "target":
            require(
                witness == "none" and entry["shortlist"] is None and entry["training"] is None,
                "target cannot speculate",
            )
            require(digest == expected[MODELS["target"]], "target must match pinned NVFP4 model")
        elif arm == "stock":
            require(
                witness == "dflash" and entry["shortlist"] is None and entry["training"] is None,
                "stock arm must stay untouched",
            )
            require(digest == expected[MODELS["stock"]], "stock must match pinned DFlash model")
        else:
            require(witness in ARM_WITNESSES[arm], f"invalid witness for {arm}")
        require(path not in expected or expected[path] == digest, "known model pin changed")
        require(sha256_file(resolved_model) == digest, f"model pin failed: {arm}")
        gguf_info = gguf_witness(resolved_model, witness)
        if arm in {"higher_precision", "one_bit_competitor"} and witness == "dflash":
            kinds = set(record(gguf_info["ffn_weights"]).values())
            allowed = (
                {"Q1_0", "IQ1_S", "IQ1_M", "TQ1_0"}
                if arm == "one_bit_competitor"
                else {"Q4_K", "Q6_K", "NVFP4", "Q4_0", "Q4_1", "Q5_K", "Q8_0", "F16", "BF16", "F32"}
            )
            require(bool(kinds) and kinds <= allowed, f"unexpected GGUF FFN precision for {arm}")
        sl_path: str | None = None
        sl_hash: str | None = None
        if entry["shortlist"] is not None:
            sl = record(entry["shortlist"])
            require(set(sl) == {"path", "sha256"}, f"invalid shortlist pin for {arm}")
            sl_path, resolved_sl = _relative_under_root(
                root, sl["path"], f"invalid shortlist path for {arm}"
            )
            sl_hash = _hex64(sl["sha256"], f"invalid shortlist sha256 for {arm}")
            require(sl_path not in expected or expected[sl_path] == sl_hash, "known pin changed")
            require(sha256_file(resolved_sl) == sl_hash, f"shortlist pin failed: {arm}")
        training_meta: Row | None = None
        if arm not in ("target", "stock"):
            tr = record(entry["training"])
            require(
                TRAINING_REQUIRED <= set(tr) <= (TRAINING_REQUIRED | TRAINING_OPTIONAL),
                f"invalid training metadata for {arm}",
            )
            require(tr["mode"] == "trained", "comparable controls must be trained, not PTQ-only")
            require(
                tr["teacher_sha256"] == expected[MODELS["target"]],
                "control trained on wrong teacher",
            )
            corpus = _hex64(tr["corpus_sha256"], f"invalid corpus sha256 for {arm}")
            expected_class = "higher_precision" if arm == "higher_precision" else "one_bit"
            require(tr["precision_class"] == expected_class, f"wrong precision class for {arm}")
            run_id = string(tr["training_run"]).strip()
            require(bool(run_id), f"missing training_run for {arm}")
            corpora.add(corpus)
            runs.add(run_id)
            parent_hash: str | None = None
            if tr.get("parent_model_sha256") is not None:
                parent_hash = _hex64(
                    tr["parent_model_sha256"], f"invalid parent_model_sha256 for {arm}"
                )
                parents[arm] = parent_hash
            training_meta = dict(
                mode="trained",
                teacher_sha256=expected[MODELS["target"]],
                corpus_sha256=corpus,
                precision_class=expected_class,
                training_run=run_id,
                **({"parent_model_sha256": parent_hash} if parent_hash is not None else {}),
            )
        models[arm] = path
        hashes[arm] = digest
        witnesses[arm] = witness
        shortlists[arm] = sl_path
        shortlist_hashes[arm] = sl_hash
        arms_meta[arm] = dict(
            path=path,
            sha256=digest,
            format=fmt,
            witness=witness,
            gguf=gguf_info,
            shortlist=dict(path=sl_path, sha256=sl_hash) if sl_path is not None else None,
            training=training_meta,
        )
    require(len(set(hashes.values())) == 5, "all five release models must be distinct")
    require(
        all(h not in hashes.values() for h in shortlist_hashes.values() if h is not None),
        "shortlist cannot alias a model",
    )
    require(len(corpora) == 1, "trained release arms must share the same pinned training corpus")
    require(
        len(runs) == 3,
        "bitdraft, higher_precision and one_bit_competitor must be separately trained",
    )
    trained_hashes = {hashes[k] for k in ("higher_precision", "one_bit_competitor", "bitdraft")}
    require(
        all(parent not in trained_hashes for parent in parents.values()),
        "trained control or competitor cannot be derived from another trained release arm",
    )
    if bundle is not None:
        verify_runtime_files(bundle)
    else:
        verify_files(root, [k for k in expected if k.startswith(FIXED) or k == VERIFIER])
    digest = sha256_file(spec)
    return ReleasePlan(
        models=models,
        hashes=hashes,
        witnesses=witnesses,
        shortlists=shortlists,
        shortlist_hashes=shortlist_hashes,
        five_way=True,
        manifest_sha256=digest,
        manifest=dict(
            schema=RELEASE5_SCHEMA,
            manifest_sha256=digest,
            runtime=runtime_record,
            arms=arms_meta,
        ),
        runtime=bundle,
    )


def release_plan(
    root: Path, spec: Path | None, *, v2: bool = False, runtime: Path | None = None
) -> ReleasePlan:
    expected = pins()
    effective_runtime = _ACTIVE_RUNTIME.get() if runtime is None else runtime
    if spec is not None:
        raw = read_json(spec)
        if "schema" in raw:
            require(v2, "five-model release requires suite13-v2")
            return _parse_release_v2(root, spec, raw, expected, runtime_override=effective_runtime)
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
        witnesses: dict[str, str | None] = {arm: DEFAULT_WITNESS.get(arm) for arm in models}
    else:
        models = MODELS.copy()
        witnesses = {arm: DEFAULT_WITNESS[arm] for arm in models}
    hashes = {k: expected[path] for k, path in models.items()}
    require(
        len(set(hashes.values())) == 4
        and all(sha256_file(root / path) == hashes[k] for k, path in models.items()),
        "model pins or distinctness",
    )
    bundle: RuntimeBundle | None = None
    if effective_runtime is not None:
        require(v2, "runtime manifest requires suite13-v2")
        bundle = load_runtime_manifest(effective_runtime)
        qualification(root, bundle.sampler_dir, runtime=bundle)
    else:
        verify_files(root, [k for k in pins() if k.startswith(FIXED) or k == VERIFIER])
    return ReleasePlan(
        models=models,
        hashes=hashes,
        witnesses=witnesses,
        shortlists={arm: None for arm in models},
        shortlist_hashes={arm: None for arm in models},
        five_way=False,
        runtime=bundle,
    )


def models_for(
    root: Path, spec: Path | None, *, v2: bool = False, runtime: Path | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    plan = release_plan(root, spec, v2=v2, runtime=runtime)
    return plan.models, plan.hashes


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
    runtime: Path | None = None,
) -> list[Row]:
    require(stage in STAGES and (not spec or stage in ("public", "batch")), "wrong scope")
    require(not v2 or stage != "dev", "DEV is outside candidate validation")
    effective_runtime = _ACTIVE_RUNTIME.get() if runtime is None else runtime
    all_tasks, proof = expanded_roster(root, out, stage) if v2 else (roster(out), {})
    tasks = panel(all_tasks, stage)
    verify_review(root, out / "assembled" if v2 else out)
    plan = release_plan(root, spec, v2=v2, runtime=effective_runtime)
    rt = plan.runtime
    arms = list(plan.models)
    blocks = schedule_blocks(tasks, arms, stage, five_way=plan.five_way)
    sampler_dir = (
        rt.sampler_dir if rt is not None else (root / "suite13" if v2 else out) / "sampler"
    )
    sampler = qualification(root, sampler_dir, runtime=rt)
    dest = run / stage
    receipt: Row = dict(
        stage=stage, models=plan.hashes, roster=ROSTER_HASH, sampler=sampler, inputs=INPUT_HASH
    )
    if rt is not None:
        receipt["runtime"] = rt.receipt_binding()
    if plan.five_way:
        receipt.update(
            release_schema=RELEASE5_SCHEMA,
            release_manifest=plan.manifest_sha256,
            shortlists=plan.shortlist_hashes,
            witnesses=plan.witnesses,
            schedule=[
                dict(
                    width=width,
                    group=group,
                    arms=arm_order,
                    count=len(block_tasks),
                    plan=json_sha256(block_tasks),
                )
                for width, group, block_tasks, arm_order in blocks
            ],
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
    result: list[Row] = []
    b1_by_id: dict[str, dict[str, Row]] = {arm: {} for arm in arms}
    wave_offsets: dict[tuple[int, str], int] = defaultdict(int)
    expected_folders: set[str] = set()
    gpus: set[str] = set()
    total = 0
    for width, group, block_tasks, arm_order in blocks:
        block_rows: dict[str, list[Row]] = {}
        for arm in arm_order:
            name = f"b{width}-{arm}" if group is None else f"b{width}-g{group}-{arm}"
            expected_folders.add(name)
            folder = dest / name
            if measure and not folder.exists():
                execute(
                    root,
                    folder,
                    arm,
                    plan.models,
                    block_tasks,
                    width,
                    binding,
                    shortlist=plan.shortlists[arm],
                    witness=plan.witnesses[arm],
                    runtime=rt,
                    sampler_sha256=sampler if rt is not None else None,
                )
            rows = validate_session(
                root,
                folder,
                arm,
                plan.models,
                block_tasks,
                width,
                binding,
                shortlist=plan.shortlists[arm],
                witness=plan.witnesses[arm],
                runtime=rt,
                sampler_sha256=sampler if rt is not None else None,
            )
            gpus.add(string(read_json(folder / "launch.json")["gpu"]))
            if group is not None and stage == "batch":
                offset = wave_offsets[width, arm]
                rows = [r | dict(wave=integer(r["wave"]) + offset) for r in rows]
                wave_offsets[width, arm] = offset + len(block_tasks) // width
            block_rows[arm] = rows
            if width == 1:
                for row in rows:
                    b1_by_id[arm][row["id"]] = row
            else:
                compare_rows(
                    rows,
                    [b1_by_id["target"][t["id"]] for t in block_tasks],
                    [b1_by_id[arm][t["id"]] for t in block_tasks],
                    block_tasks,
                )
            for t, r in zip(block_tasks, rows, strict=True):
                result.append(
                    {k: v for k, v in t.items() if k != "tokens"}
                    | r
                    | dict(width=width, stage=stage)
                )
            total += len(rows)
            print("validated", stage, width, arm, total, "requests", flush=True)
        if width == 1:
            for arm in arm_order:
                compare_rows(block_rows[arm], block_rows["target"], block_rows[arm], block_tasks)
    for arm in arms:
        compare_rows(
            [b1_by_id[arm][t["id"]] for t in tasks],
            [b1_by_id["target"][t["id"]] for t in tasks],
            [b1_by_id[arm][t["id"]] for t in tasks],
            tasks,
        )
    require(
        len(gpus) == 1
        and release_plan(root, spec, v2=v2, runtime=effective_runtime) == plan
        and qualification(root, sampler_dir, runtime=rt) == sampler,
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
    sessions = {p.parent.name: sha256_file(p) for p in sorted(dest.glob("*/seal.json"))}
    if plan.five_way:
        dirs = {p.name for p in dest.iterdir() if p.is_dir()}
        require(
            set(sessions) == expected_folders and dirs == expected_folders,
            "unexpected or missing session directory",
        )
    bound = receipt | dict(
        gpu=gpus.pop(),
        rows=json_sha256(result),
        sessions=sessions,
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
