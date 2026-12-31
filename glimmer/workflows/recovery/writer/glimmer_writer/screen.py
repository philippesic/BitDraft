from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from bitdraft.data.protection import (
    ProtectedCode,
    admit_same_purpose_identities,
    bind_bank_role,
    canonical_identity,
    has_heldout_identity,
    has_heldout_record_identity,
    protected_names,
    sensitive_text,
    source_names,
)
from bitdraft.data.writer import stream_aliases
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    atomic_write_jsonl,
    canonical_json,
    file_ref,
    integer,
    parse_json,
    read_json,
    rebase_ref,
    record,
    sequence,
    sha256_file,
    string,
    write_json,
)

from .codec import DEFAULT_GROUP_SIZE, encoded_byte_size
from .spec import (
    GLIMMER_GGUF_TAPS,
    GLIMMER_HIDDEN_SIZE,
    GlimmerGeometry,
    validate_non_iq3_target,
)


def estimate_storage_budget(
    *,
    records: int,
    mean_tokens: int = 2048,
    max_tokens: int = 4096,
    geometry: GlimmerGeometry = GlimmerGeometry(),
) -> Record:
    """Compute exact byte and GiB budgets for Glimmer five-tap and fused storage formats."""
    if records < 1 or mean_tokens < 1 or max_tokens < 1:
        raise ValueError("records, mean_tokens, and max_tokens must be positive")
    h = geometry.hidden_size
    c5 = geometry.concat_width
    g = geometry.group_size
    total_tokens = records * mean_tokens

    fused_i8_per_rec = encoded_byte_size(mean_tokens, h, g)
    fused_f16_per_rec = mean_tokens * h * 2
    raw_5tap_i8_per_rec = encoded_byte_size(mean_tokens, c5, g)
    raw_5tap_f16_per_rec = mean_tokens * c5 * 2
    peak_raw_5tap_f16_scratch = max_tokens * c5 * 2
    peak_raw_5tap_f32_scratch = max_tokens * c5 * 4

    gib = float(1024**3)
    return {
        "records": records,
        "mean_tokens_per_record": mean_tokens,
        "max_tokens_per_record": max_tokens,
        "total_tokens": total_tokens,
        "hidden_size": h,
        "num_taps": geometry.num_taps,
        "concat_width": c5,
        "group_size": g,
        "bytes_per_token": {
            "fused_int8_g128": h + (h // g) * 2,
            "fused_f16": h * 2,
            "raw_5tap_int8_g128": c5 + (c5 // g) * 2,
            "raw_5tap_f16": c5 * 2,
        },
        "total_bytes": {
            "fused_int8_g128": records * fused_i8_per_rec,
            "fused_f16": records * fused_f16_per_rec,
            "raw_5tap_int8_g128": records * raw_5tap_i8_per_rec,
            "raw_5tap_f16": records * raw_5tap_f16_per_rec,
        },
        "total_gib": {
            "fused_int8_g128": round(records * fused_i8_per_rec / gib, 2),
            "fused_f16": round(records * fused_f16_per_rec / gib, 2),
            "raw_5tap_int8_g128": round(records * raw_5tap_i8_per_rec / gib, 2),
            "raw_5tap_f16": round(records * raw_5tap_f16_per_rec / gib, 2),
        },
        "peak_single_record_scratch_gib": {
            "raw_5tap_f16": round(peak_raw_5tap_f16_scratch / gib, 3),
            "raw_5tap_f32": round(peak_raw_5tap_f32_scratch / gib, 3),
        },
    }


def _row_text(row: Record) -> str:
    parts: list[str] = []
    for item in sequence(row.get("messages", [])):
        content = record(item).get("content")
        if isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)


def _stratified_order(rows: list[Record], seed: int) -> list[Record]:
    """Deterministic category-stratified ordering so every prefix (1K-A, 1K-B, 3K, 10K) is balanced."""
    strata: dict[str, list[tuple[str, int]]] = {}
    for index, row in enumerate(rows):
        cat = string(row.get("category", "general"))
        digest = canonical_identity({"id": row["id"], "seed": seed})
        strata.setdefault(cat, []).append((digest, index))
    placed: list[tuple[float, str, int]] = []
    for members in strata.values():
        members.sort()
        offset = int(members[0][0][:8], 16) / float(16**8)
        for rank, (digest, index) in enumerate(members):
            placed.append(((rank + offset) / len(members), digest, index))
    return [rows[index] for _, _, index in sorted(placed)]


def load_exclusions(exclusion_paths: list[Path], dev_bank_paths: list[Path] = []) -> set[str]:
    protected: set[str] = {"heldout24"}
    for path in exclusion_paths:
        raw = read_json(path)
        if raw.get("schema") == "bank-protection-v1":
            protected.update(protected_names(path))
        elif "identities" in raw:
            protected.update(string(v).strip() for v in sequence(raw["identities"]) if string(v).strip())
        else:
            raise ValueError(f"unsupported exclusion file format: {path}")
    for path in dev_bank_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = record(parse_json(line))
                protected.update(source_names(row))
                if "token_sha256" in row:
                    protected.add(string(row["token_sha256"]).strip())
    return protected


def plan_glimmer_screen(
    bank_path: Path,
    output_dir: Path,
    *,
    target_sha256: str,
    target_precision: str = "nvfp4",
    target_name: str | None = None,
    allow_synthetic_target: bool = False,
    exclusion_paths: list[Path] | None = None,
    dev_bank_paths: list[Path] | None = None,
    gate_text_paths: list[Path] | None = None,
    seed: int = 8101,
    total_records: int = 10000,
    draw_a_count: int = 1000,
    draw_b_count: int = 1000,
    subset_c_count: int = 3000,
    calibration_count: int = 0,
    max_total_tokens: int = 4096,
    geometry: GlimmerGeometry = GlimmerGeometry(),
) -> Record:
    """Build a repeatable, exclusion-cleared Glimmer NVFP4 screen plan with disjoint draws.

    Partition layout inside the ordered screen (total_records):
      - draw_a:   [0, draw_a_count)                                   (e.g. 1K draw A)
      - draw_b:   [draw_a_count, draw_a_count + draw_b_count)         (e.g. 1K draw B, strictly disjoint from A)
      - subset_c: [0, subset_c_count)                                 (e.g. 3K subset = draw_a + draw_b + extra)
      - screen:   [0, total_records)                                  (e.g. full 10K screen)
      - calibration (optional): drawn from disjoint rows outside screen, mutually protected.
    """
    verified_target = validate_non_iq3_target(
        target_sha256=target_sha256,
        target_precision=target_precision,
        target_name=target_name,
        allow_synthetic=allow_synthetic_target,
    )
    if (
        total_records < 2
        or draw_a_count < 1
        or draw_b_count < 1
        or draw_a_count + draw_b_count > total_records
        or not (draw_a_count + draw_b_count <= subset_c_count <= total_records)
        or calibration_count < 0
    ):
        raise ValueError(
            f"invalid screen partition counts: total={total_records}, draw_a={draw_a_count}, "
            f"draw_b={draw_b_count}, subset_c={subset_c_count}, calibration={calibration_count}"
        )

    protected = load_exclusions(exclusion_paths or [], dev_bank_paths or [])
    gate_texts: list[str] = []
    for gpath in gate_text_paths or []:
        with gpath.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    gate_texts.append(string(record(parse_json(line))["text"]))
    gate_code = ProtectedCode(gate_texts) if gate_texts else None

    eligible: list[Record] = []
    rejected: Counter[str] = Counter()
    roles: dict[str, str] = {}
    bank_resolved = bank_path.resolve()
    with bank_resolved.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = record(parse_json(line))
            row_role = string(row.get("role", ""))
            if row_role != "train":
                # Keep non-train rows out of the screen AND add their identities to protected!
                protected.update(source_names(row))
                if "token_sha256" in row:
                    protected.add(string(row["token_sha256"]).strip())
                rejected["non_train_role"] += 1
                continue
            names = source_names(row) | {string(row["token_sha256"]).strip()}
            if (
                names & protected
                or has_heldout_identity(names)
                or has_heldout_record_identity(row)
            ):
                rejected["protected_or_heldout"] += 1
                continue
            if sensitive_text(row):
                rejected["sensitive_text"] += 1
                continue
            if gate_code is not None and gate_code.matches(_row_text(row)):
                rejected["gate_shingle_overlap"] += 1
                continue
            if integer(row["input_tokens"]) + integer(row["output_cap"]) > max_total_tokens:
                rejected["exceeds_max_total_tokens"] += 1
                continue
            eligible.append(row)

    ordered = _stratified_order(eligible, seed)

    # Deduplicate strictly across identities, family aliases, and prompt hashes using BitDraft's guard.
    identities: dict[str, tuple[str, bool]] = {}
    seen_ids: set[str] = set()
    admitted: list[Record] = []
    needed = total_records + calibration_count
    for row in ordered:
        if len(admitted) >= needed:
            break
        prompt_hash = string(row["token_sha256"]).strip()
        row_view = row | {"aliases": stream_aliases(row)}
        try:
            bind_bank_role(row, roles)
            admit_same_purpose_identities(
                row_view,
                prompt_hash,
                identities,
                seen_ids,
                protected,
                include_messages=True,
            )
        except ValueError:
            rejected["duplicate_or_collision"] += 1
            continue
        admitted.append(row)

    if len(admitted) < needed:
        raise ValueError(
            f"insufficient clean TRAIN supply: needed {needed} (screen={total_records}, "
            f"calibration={calibration_count}), got {len(admitted)}; rejected={dict(rejected)}"
        )

    screen_rows = admitted[:total_records]
    cal_rows = admitted[total_records : total_records + calibration_count]

    draw_a_rows = screen_rows[:draw_a_count]
    draw_b_rows = screen_rows[draw_a_count : draw_a_count + draw_b_count]
    subset_c_rows = screen_rows[:subset_c_count]

    # Verify strict disjointness between draw_a, draw_b, and calibration across IDs & prompt hashes.
    def _row_keys(items: list[Record]) -> tuple[set[str], set[str]]:
        return (
            {string(r["id"]) for r in items},
            {string(r["token_sha256"]) for r in items},
        )

    a_ids, a_prompts = _row_keys(draw_a_rows)
    b_ids, b_prompts = _row_keys(draw_b_rows)
    s_ids, s_prompts = _row_keys(screen_rows)
    c_ids, c_prompts = _row_keys(cal_rows)
    if (a_ids & b_ids) or (a_prompts & b_prompts):
        raise ValueError("internal error: draw_a and draw_b overlap")
    if (s_ids & c_ids) or (s_prompts & c_prompts):
        raise ValueError("internal error: screen and calibration overlap")

    output_dir.mkdir(parents=True, exist_ok=True)
    draws_dir = output_dir / "draws"
    draws_dir.mkdir(parents=True, exist_ok=True)

    # Mutual protection: screen protection excludes calibration; calibration excludes screen.
    cal_identities: set[str] = set()
    for row in cal_rows:
        cal_identities.update(source_names(row))
        cal_identities.add(string(row["token_sha256"]).strip())
    screen_identities: set[str] = set()
    for row in screen_rows:
        screen_identities.update(source_names(row))
        screen_identities.add(string(row["token_sha256"]).strip())

    screen_protected = protected | cal_identities
    prot_path = output_dir / "protection.json"
    atomic_write_bytes(
        prot_path,
        canonical_json({"schema": "bank-protection-v1", "identities": sorted(screen_protected)}),
    )
    prot_ref_root = file_ref(prot_path, output_dir)
    prot_ref_draws = file_ref(prot_path, draws_dir)

    def _write_draw(name: str, items: list[Record], prot_ref: Record) -> Record:
        path = draws_dir / f"{name}.jsonl"
        atomic_write_jsonl(path, (row | {"protection": prot_ref} for row in items))
        cats = Counter(string(r.get("category", "general")) for r in items)
        mean_len = math.ceil(
            sum(integer(r["input_tokens"]) + integer(r["output_cap"]) for r in items) / len(items)
        )
        return {
            "name": name,
            "records": len(items),
            "ids": [string(r["id"]) for r in items],
            "ids_sha256": canonical_identity([string(r["id"]) for r in items]),
            "categories": dict(sorted(cats.items())),
            "file": file_ref(path, output_dir),
            "budget_at_row_cap": estimate_storage_budget(
                records=len(items),
                mean_tokens=mean_len,
                max_tokens=max_total_tokens,
                geometry=geometry,
            ),
        }

    draws_info: Record = {
        "draw_a": _write_draw("draw_a", draw_a_rows, prot_ref_draws),
        "draw_b": _write_draw("draw_b", draw_b_rows, prot_ref_draws),
        "subset_c": _write_draw("subset_c", subset_c_rows, prot_ref_draws),
        "screen": _write_draw("screen", screen_rows, prot_ref_draws),
    }

    cal_info: Record | None = None
    if cal_rows:
        cal_protected = protected | screen_identities
        cal_prot_path = output_dir / "calibration-protection.json"
        atomic_write_bytes(
            cal_prot_path,
            canonical_json({"schema": "bank-protection-v1", "identities": sorted(cal_protected)}),
        )
        cal_info = _write_draw("calibration", cal_rows, file_ref(cal_prot_path, draws_dir))
        cal_info["protection"] = file_ref(cal_prot_path, output_dir)

    plan: Record = {
        "schema": "glimmer-screen-plan-v1",
        "seed": seed,
        "target_sha256": verified_target,
        "target_precision": target_precision,
        "source_bank": file_ref(bank_resolved, output_dir),
        "geometry": geometry.to_record(),
        "protection": prot_ref_root,
        "protected_count": len(screen_protected),
        "rejected": dict(sorted(rejected.items())),
        "disjoint_proof": {
            "draw_a_vs_draw_b_id_overlap": 0,
            "draw_a_vs_draw_b_prompt_overlap": 0,
            "screen_vs_calibration_overlap": 0,
            "heldout24_present": False,
        },
        "draws": draws_info,
        "budget_2048_reference": estimate_storage_budget(
            records=total_records,
            mean_tokens=2048,
            max_tokens=max_total_tokens,
            geometry=geometry,
        ),
    }
    if cal_info is not None:
        plan["calibration"] = cal_info

    plan_path = write_json(output_dir / "screen-plan.json", plan)
    return plan | {"plan_file": file_ref(plan_path)}


def verify_screen_plan(plan_path: Path) -> Record:
    """Independently verify a screen-plan.json: pins, disjointness, heldout exclusions, and non-IQ3."""
    resolved = plan_path.resolve()
    root = resolved.parent
    plan = read_json(resolved)
    if plan.get("schema") != "glimmer-screen-plan-v1":
        raise ValueError("unsupported screen plan schema")
    precision = string(plan.get("target_precision", ""))
    validate_non_iq3_target(
        target_sha256=string(plan["target_sha256"]),
        target_precision=precision,
        allow_synthetic=(precision == "synthetic-nvfp4"),
    )
    prot_ref = record(plan["protection"])
    prot_path = (root / string(prot_ref["path"])).resolve()
    if sha256_file(prot_path) != string(prot_ref["sha256"]):
        raise ValueError("screen protection.json sha256 mismatch")
    protected = protected_names(prot_path)
    if "heldout24" not in protected:
        raise ValueError("screen protection missing heldout24")

    draws = record(plan["draws"])
    loaded_ids: dict[str, set[str]] = {}
    loaded_prompts: dict[str, set[str]] = {}
    for name in ("draw_a", "draw_b", "subset_c", "screen"):
        entry = record(draws[name])
        fref = record(entry["file"])
        fpath = (root / string(fref["path"])).resolve()
        if sha256_file(fpath) != string(fref["sha256"]):
            raise ValueError(f"draw {name} file sha256 mismatch")
        ids: list[str] = []
        prompts: set[str] = set()
        with fpath.open(encoding="utf-8") as handle:
            for line in handle:
                row = record(parse_json(line))
                rid = string(row["id"])
                p_hash = string(row["token_sha256"]).strip()
                names = source_names(row) | {p_hash}
                if (
                    string(row["role"]) != "train"
                    or names & protected
                    or has_heldout_identity(names)
                    or has_heldout_record_identity(row)
                ):
                    raise ValueError(f"draw {name} row {rid} violates protection or heldout guard")
                ids.append(rid)
                prompts.add(p_hash)
        if ids != [string(v) for v in sequence(entry["ids"])]:
            raise ValueError(f"draw {name} ids disagree with plan")
        if len(ids) != len(set(ids)) or len(prompts) != len(ids):
            raise ValueError(f"draw {name} contains duplicate ids or prompts")
        loaded_ids[name] = set(ids)
        loaded_prompts[name] = prompts

    if loaded_ids["draw_a"] & loaded_ids["draw_b"]:
        raise ValueError("draw_a and draw_b share record IDs")
    if loaded_prompts["draw_a"] & loaded_prompts["draw_b"]:
        raise ValueError("draw_a and draw_b share tokenized prompts")
    if not (loaded_ids["draw_a"] | loaded_ids["draw_b"]) <= loaded_ids["subset_c"] <= loaded_ids["screen"]:
        raise ValueError("draw hierarchy invariant broken (draw_a | draw_b <= subset_c <= screen)")

    cal_count = 0
    if "calibration" in plan:
        cal_entry = record(plan["calibration"])
        cal_path = (root / string(record(cal_entry["file"])["path"])).resolve()
        if sha256_file(cal_path) != string(record(cal_entry["file"])["sha256"]):
            raise ValueError("calibration draw sha256 mismatch")
        cal_ids: set[str] = set()
        cal_prompts: set[str] = set()
        with cal_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = record(parse_json(line))
                cal_ids.add(string(row["id"]))
                cal_prompts.add(string(row["token_sha256"]).strip())
        if (cal_ids & loaded_ids["screen"]) or (cal_prompts & loaded_prompts["screen"]):
            raise ValueError("calibration overlaps screen")
        cal_count = len(cal_ids)

    return {
        "status": "verified",
        "draw_a": len(loaded_ids["draw_a"]),
        "draw_b": len(loaded_ids["draw_b"]),
        "subset_c": len(loaded_ids["subset_c"]),
        "screen": len(loaded_ids["screen"]),
        "calibration": cal_count,
        "target_sha256": string(plan["target_sha256"]),
        "target_precision": precision,
        "plan_file": rebase_ref(file_ref(resolved), root),
    }
