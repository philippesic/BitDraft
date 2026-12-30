import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import torch

import bitdraft.data.isolation as isolation
from bitdraft.clock import now
from bitdraft.config import MAXIMUM_SLOTS, TrainConfig
from bitdraft.data.protection import has_heldout_record_identity
from bitdraft.io import (
    Record,
    file_ref,
    integer,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_file,
    string,
)
from bitdraft.model.w1m import W1M, Geometry
from bitdraft.model.weights import fusion_identity, load_w1m
from bitdraft.supervision import prompt_identity
from bitdraft.train.dataset import (
    TAP_SEMANTICS,
    TAPS,
    CaptureCache,
    capture_supervision,
)

ROW_FIELDS = ("id", "source", "group", "topic", "aliases", "role", "ancestry")
DEFAULT_BANDS = (512, 2048, 8192)


def _check_dev(corpus: Record, root: Path) -> None:
    if corpus.get("target_sha256") == isolation.TARGET:
        clearance = isolation.Clearance()
        for item in sequence(corpus["records"]):
            row = record(item)
            if row["role"] == "dev":
                meta = read_json(isolation.pinned(row["metadata"], root))
                if (
                    meta.get("target_sha256") != isolation.TARGET
                    or isolation.dev_key(row, prompt_identity(meta)) not in clearance.dev
                ):
                    raise ValueError("unknown DEV isolation input")


def _load_dev_spec(
    spec_path: Path,
) -> tuple[dict[str, tuple[Record, Path, str]], list[tuple[str, int]] | None, dict[str, Path]]:
    raw = read_json(spec_path)
    schema = raw.get("schema")
    root = spec_path.parent
    if schema in ("training-diagnostics-v1", "training-diagnostics-group-v1"):
        corpus_path = resolve_ref(raw["corpus"], root, verify=True)
        corpus = read_json(corpus_path)
        _check_dev(corpus, corpus_path.parent)
        entries: dict[str, tuple[Record, Path, str]] = {}
        for item in sequence(corpus["records"]):
            row = record(item)
            if row.get("role") != "dev":
                raise ValueError("diagnostics require a DEV-only corpus")
            if has_heldout_record_identity(row):
                raise ValueError("protected identity refused in DEV diagnostics")
            name = string(row["id"])
            topic = row.get("topic")
            category = topic.strip() if isinstance(topic, str) and topic.strip() else "unclassified"
            entries[name] = (row, corpus_path.parent, category)
        windows = sorted(
            (string(record(v)["id"]), integer(record(v)["anchor"]))
            for v in sequence(raw["windows"])
        )
        groups = {
            name: resolve_ref(val, root, verify=True)
            for name, val in record(raw.get("groups", {})).items()
        }
        return entries, windows, groups
    if schema in (1, "fused-corpus-v1"):
        _check_dev(raw, root)
        entries = {}
        for item in sequence(raw["records"]):
            row = record(item)
            if row.get("role") != "dev":
                continue
            if has_heldout_record_identity(row):
                raise ValueError("protected identity refused in DEV diagnostics")
            name = string(row["id"])
            topic = row.get("topic")
            category = topic.strip() if isinstance(topic, str) and topic.strip() else "unclassified"
            entries[name] = (row, root, category)
        if not entries:
            raise ValueError("DEV corpus contains no dev records")
        return entries, None, {}
    raise ValueError("unsupported DEV diagnostics manifest: " + str(schema))


def _measure_dev(
    model: W1M,
    entries: dict[str, tuple[Record, Path, str]],
    fixed_windows: list[tuple[str, int]] | None,
    slots: int,
) -> Record:
    size = model.block(slots)
    device = model.vocabulary.device
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else []
    losses: list[float] = []
    matched = labels_count = 0
    positions = [[0, 0, 0] for _ in range(MAXIMUM_SLOTS - 1)]
    categories: dict[str, list[tuple[float, int, int]]] = {}
    model_fusion_sha: str | None = None
    with CaptureCache(hidden=model.geometry.hidden, verify=True) as cache, torch.no_grad():
        pairs: list[tuple[str, int | None]] = (
            [(name, anchor) for name, anchor in fixed_windows]
            if fixed_windows is not None
            else [(name, None) for name in sorted(entries)]
        )
        for name, target_anchor in pairs:
            row, root, category = entries[name]
            capture = cache.get(name, row, root)
            if capture.fused:
                if model_fusion_sha is None:
                    model_fusion_sha = fusion_identity(model.fusion.operand)
                if capture.fusion_sha256 != model_fusion_sha:
                    raise ValueError("DEV capture and model fusion table identities differ")
            selected = (
                [w for w in capture.windows if w.anchor == target_anchor]
                if target_anchor is not None
                else list(capture.windows)
            )
            if target_anchor is not None and len(selected) != 1:
                raise ValueError("diagnostic anchor not found in capture: " + name)
            for window in selected:
                length = min(len(window.labels), size - 1)
                if length < 1:
                    continue
                logits = model.forward(
                    capture.features, capture.tokens, window.anchor, size, capture.fused
                )[1 : 1 + length]
                labels = torch.tensor(window.labels[:length], device=device, dtype=torch.int64)
                loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
                weights = torch.exp(-torch.arange(length, device=device, dtype=torch.float32) / 7.0)
                value = (loss * weights).sum() / weights.sum()
                if not bool(torch.isfinite(value)):
                    raise ValueError("nonfinite diagnostic loss")
                losses.append(float(value))
                hits = logits.argmax(dim=-1) == labels
                correct = int(hits.sum())
                survived = 1
                for pos in range(length):
                    hit = int(hits[pos])
                    survived *= hit
                    positions[pos][0] += 1
                    positions[pos][1] += hit
                    positions[pos][2] += survived
                matched += correct
                labels_count += length
                categories.setdefault(category, []).append((float(value), correct, length))
    if not torch.equal(cpu_rng, torch.get_rng_state()) or any(
        not torch.equal(a, b)
        for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all() if cuda_rng else [], strict=True)
    ):
        raise ValueError("diagnostics changed training RNG")
    if not losses or not labels_count:
        raise ValueError("DEV evaluation produced no supervised windows")
    return {
        "windows": len(losses),
        "labels": labels_count,
        "mean_loss": sum(losses) / len(losses),
        "top1": matched / labels_count,
        "by_category": {
            cat: {
                "windows": len(vals),
                "mean_loss": sum(v[0] for v in vals) / len(vals),
                "labels": sum(v[2] for v in vals),
                "top1": sum(v[1] for v in vals) / sum(v[2] for v in vals),
            }
            for cat, vals in sorted(categories.items())
        },
        "slots": size,
        "positions": {
            "windows": [v[0] for v in positions],
            "hits": [v[1] for v in positions],
            "survivors": [v[2] for v in positions],
            "top1": [v[1] / v[0] if v[0] else None for v in positions],
            "prefix_survival": [v[2] / v[0] if v[0] else None for v in positions],
        },
    }


def evaluate_dev(
    model: W1M, dev_corpus: Path, slots: int | None = None, device: str = "cuda"
) -> Record:
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if model.vocabulary.device.type != device:
        model.to(device)
    effective_slots = min(MAXIMUM_SLOTS, model.geometry.slots) if slots is None else slots
    began = now()
    entries, fixed_windows, groups = _load_dev_spec(dev_corpus.resolve())
    result = _measure_dev(model, entries, fixed_windows, effective_slots)
    if not groups:
        return result
    base_seconds = now() - began
    group_results: Record = {}
    for name, group_path in sorted(groups.items()):
        start = now()
        g_entries, g_windows, _ = _load_dev_spec(group_path)
        group_results[name] = {
            **_measure_dev(model, g_entries, g_windows, effective_slots),
            "seconds": now() - start,
        }
    return {
        **result,
        "base_seconds": base_seconds,
        "groups": group_results,
        "added_seconds": now() - began - base_seconds,
    }


def _adam_float(value: object, label: str) -> float:
    if type(value) not in (float, int):
        raise ValueError("checkpoint Adam group invalid " + label)
    result = float(cast(float, value))
    if not math.isfinite(result):
        raise ValueError("checkpoint Adam group invalid " + label)
    return result


def verify_checkpoint_adam(
    model: W1M,
    saved: Record,
    updates: int,
    cursor: int,
    *,
    optimizer_groups: list[Record] | None = None,
    optimizer_age: int | None = None,
) -> int:
    if "param_groups" not in saved:
        raise ValueError("checkpoint missing Adam param_groups")
    groups = sequence(saved["param_groups"])
    params: list[torch.nn.Parameter] = []
    expected_groups: list[Record] = []
    for name, values in model.parameter_groups().items():
        start = len(params)
        params.extend(values)
        expected_groups.append(
            {
                "name": name,
                "params": list(range(start, len(params))),
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "weight_decay": 0.0,
                "amsgrad": False,
                "maximize": False,
            }
        )
    current = expected_groups if optimizer_groups is None else optimizer_groups
    if len(groups) != len(current):
        raise ValueError("checkpoint Adam group count mismatch")
    allowed_base = {
        "name",
        "params",
        "lr",
        "betas",
        "eps",
        "weight_decay",
        "amsgrad",
        "maximize",
        "foreach",
        "capturable",
        "differentiable",
        "fused",
        "decoupled_weight_decay",
    }
    for raw_group, raw_fresh in zip(groups, current, strict=True):
        grp = record(raw_group)
        fresh = record(raw_fresh)
        unknown = sorted(set(grp) - (allowed_base | set(fresh)))
        if unknown:
            raise ValueError("checkpoint Adam group unexpected keys: " + ", ".join(unknown))
        if type(grp.get("name")) is not str or grp["name"] != fresh["name"]:
            raise ValueError("checkpoint Adam group mismatch: name")
        saved_params = grp.get("params")
        if (
            not isinstance(saved_params, list)
            or any(type(i) is not int for i in saved_params)
            or saved_params != fresh["params"]
        ):
            raise ValueError("checkpoint Adam group mismatch: params")
        if _adam_float(grp.get("lr"), "lr") < 0.0:
            raise ValueError("checkpoint Adam group invalid lr")
        raw_betas = grp.get("betas")
        if not isinstance(raw_betas, (tuple, list)) or len(raw_betas) != 2:
            raise ValueError("checkpoint Adam group mismatch: betas")
        b0 = _adam_float(raw_betas[0], "betas")
        b1 = _adam_float(raw_betas[1], "betas")
        if not (0.0 <= b0 < 1.0 and 0.0 <= b1 < 1.0):
            raise ValueError("checkpoint Adam group invalid betas")
        fresh_betas = cast(tuple[float, float], fresh["betas"])
        if (b0, b1) != (float(fresh_betas[0]), float(fresh_betas[1])):
            raise ValueError("checkpoint Adam group mismatch: betas")
        eps = _adam_float(grp.get("eps"), "eps")
        if eps <= 0.0 or eps != float(cast(float, fresh["eps"])):
            raise ValueError("checkpoint Adam group mismatch: eps")
        weight_decay = _adam_float(grp.get("weight_decay"), "weight_decay")
        if weight_decay < 0.0 or weight_decay != float(cast(float, fresh["weight_decay"])):
            raise ValueError("checkpoint Adam group mismatch: weight_decay")
        for flag in ("amsgrad", "maximize"):
            val = grp.get(flag)
            if type(val) is not bool or val is not False or val != fresh[flag]:
                raise ValueError("checkpoint Adam group mismatch: " + flag)
        for flag in ("differentiable", "capturable"):
            if flag in grp:
                val = grp[flag]
                if type(val) is not bool or val is not False:
                    raise ValueError("checkpoint Adam group unsupported flag: " + flag)
        for flag in ("foreach", "fused"):
            if flag in grp and grp[flag] is not None and type(grp[flag]) is not bool:
                raise ValueError("checkpoint Adam group invalid boolean flag: " + flag)
        if "decoupled_weight_decay" in grp:
            val = grp["decoupled_weight_decay"]
            if type(val) is not bool or val is not True:
                raise ValueError("checkpoint Adam group unsupported flag: decoupled_weight_decay")
    states = saved.get("state")
    if not isinstance(states, dict):
        raise ValueError("invalid checkpoint Adam state")
    if optimizer_age is not None:
        if type(optimizer_age) is not int or not cursor <= optimizer_age <= updates:
            raise ValueError("checkpoint optimizer_age outside valid range")
        if not states:
            if optimizer_age != 0:
                raise ValueError("checkpoint Adam state missing for nonzero optimizer_age")
            return 0
        if optimizer_age == 0:
            raise ValueError("checkpoint Adam state present for zero optimizer_age")
    elif not states:
        if updates == 0:
            return 0
        raise ValueError("checkpoint Adam state missing for nonzero updates")
    if set(states) != set(range(len(params))):
        raise ValueError("checkpoint Adam parameter coverage mismatch")
    age: int | None = None
    seen_ids: set[int] = set()
    seen_storages: set[tuple[torch.device, int]] = set()
    storage_ranges: dict[torch.device, list[tuple[int, int]]] = {}

    def _check_unique_storage(tensor: torch.Tensor, label: str) -> None:
        tid = id(tensor)
        if tid in seen_ids:
            raise ValueError("checkpoint Adam state shares storage: " + label)
        seen_ids.add(tid)
        storage = tensor.untyped_storage()
        nbytes = int(storage.nbytes())
        if nbytes > 0:
            ptr = int(storage.data_ptr())
            key = (tensor.device, ptr)
            if key in seen_storages:
                raise ValueError("checkpoint Adam state shares storage: " + label)
            seen_storages.add(key)
            storage_ranges.setdefault(tensor.device, []).append((ptr, ptr + nbytes))

    for index, param in enumerate(params):
        state = record(states[index])
        step = state.get("step")
        if (
            not torch.is_tensor(step)
            or step.ndim != 0
            or step.dtype != torch.float32
            or not step.is_contiguous()
        ):
            raise ValueError("invalid checkpoint Adam step")
        _check_unique_storage(step, "step")
        count = float(step)
        if not math.isfinite(count) or not count.is_integer():
            raise ValueError("invalid checkpoint Adam step")
        step_int = int(count)
        if optimizer_age is not None:
            if step_int != optimizer_age:
                raise ValueError("checkpoint Adam step disagrees with optimizer_age")
        elif not max(1, cursor) <= step_int <= updates:
            raise ValueError("checkpoint Adam step outside update range")
        if age is not None and step_int != age:
            raise ValueError("inconsistent checkpoint Adam steps")
        age = step_int
        for key in ("exp_avg", "exp_avg_sq"):
            value = state.get(key)
            if (
                not torch.is_tensor(value)
                or value.shape != param.shape
                or value.dtype != param.dtype
                or not value.is_contiguous()
                or (param.is_contiguous() and value.stride() != param.stride())
                or not bool(torch.isfinite(value).all())
                or (key == "exp_avg_sq" and value.numel() > 0 and bool(value.amin() < 0))
            ):
                raise ValueError("invalid checkpoint Adam moment: " + key)
            _check_unique_storage(value, key)
    for ranges in storage_ranges.values():
        ranges.sort()
        for prev_idx in range(len(ranges) - 1):
            if ranges[prev_idx][1] > ranges[prev_idx + 1][0]:
                raise ValueError("checkpoint Adam state storages overlap")
    assert age is not None
    return age


def _restore_eval_checkpoint(model: W1M, checkpoint: Path, *, bounded_latents: bool) -> int:
    state = record(
        cast(object, torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
    )
    schema = state.get("schema")
    if schema not in ("checkpoint-v2", 3, 4, 5):
        raise ValueError("unsupported checkpoint schema: " + str(schema))
    if (
        state.get("geometry") != model.geometry.to_dict()
        or state.get("mask") != model.mask
        or integer(state.get("gate_up_bits", 4)) != model.gate_up_bits
    ):
        raise ValueError("checkpoint geometry, mask, or gate_up_bits mismatch")
    if type(state.get("plain")) is not bool or state.get("plain") != model.plain:
        raise ValueError("checkpoint plain mode mismatch")
    if not isinstance(state.get("resume_inputs"), dict):
        raise ValueError("checkpoint missing model identity")
    saved_inputs = record(state["resume_inputs"])
    expected_identities = {
        "source": model.source_sha256,
        "baseline": model.baseline_sha256,
        "vocabulary": model.vocabulary_sha256,
    }
    for key, expected_sha in expected_identities.items():
        if saved_inputs.get(key) != expected_sha:
            raise ValueError("checkpoint model identity mismatch: " + key)
    saved_updates = integer(state["updates"])
    saved_cursor = integer(state["cursor"])
    if saved_updates < 0 or saved_cursor < 0:
        raise ValueError("invalid checkpoint update or cursor count")
    lineage = [string(v) for v in sequence(state.get("lineage", []))]
    if not 0 <= saved_cursor <= saved_updates or (not lineage and saved_cursor != saved_updates):
        raise ValueError("checkpoint cursor and updates disagree")
    saved_optimizer_age = (
        integer(state["optimizer_age"])
        if "optimizer_age" in state and state["optimizer_age"] is not None
        else None
    )
    if not isinstance(state.get("optimizer"), dict):
        raise ValueError("checkpoint missing optimizer state")
    verify_checkpoint_adam(
        model,
        record(state["optimizer"]),
        saved_updates,
        saved_cursor,
        optimizer_age=saved_optimizer_age,
    )
    saved_model = record(state["model"])
    expected = dict(model.named_parameters(remove_duplicate=False))
    if set(saved_model) != set(expected):
        raise ValueError("checkpoint parameter coverage mismatch")
    shared: dict[torch.Tensor, torch.Tensor] = {}
    for name, value in saved_model.items():
        if (
            not torch.is_tensor(value)
            or value.shape != expected[name].shape
            or value.dtype != expected[name].dtype
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError("checkpoint tensor shape, dtype, or finiteness mismatch: " + name)
        first = shared.setdefault(expected[name], value)
        if first is not value and not torch.equal(first, value):
            raise ValueError("checkpoint tied parameter mismatch: " + name)
        if bounded_latents and name.endswith(".latent_sign") and bool(value.abs().amax() > 1):
            raise ValueError("checkpoint sign master outside [-1,1]")
        if (
            not model.plain
            and (
                ("gain" in model.features.off and name.endswith(".log_gain"))
                or ("midpoint" in model.features.off and name.endswith(".midpoint"))
            )
            and bool((value != 0).any())
        ):
            raise ValueError("checkpoint off feature parameter not at identity: " + name)
    with torch.no_grad():
        for name, param in expected.items():
            param.copy_(cast(torch.Tensor, saved_model[name]))
    model.verify_features()
    return saved_updates


def evaluate_dev_checkpoint(
    config: TrainConfig,
    dev_corpus: Path,
    *,
    checkpoint: Path | None = None,
    slots: int | None = None,
) -> Record:
    geometry = Geometry.from_dict(config.geometry)
    model = load_w1m(
        config.source,
        config.baseline,
        config.vocabulary,
        geometry=geometry,
        plain=config.plain,
        features=None if config.plain else config.features,
        latent_multiple=config.optimization.latent_multiple,
        gate_up_bits=config.gate_up_bits,
    )
    if checkpoint is not None:
        ckpt_path = checkpoint.resolve()
        saved_updates = _restore_eval_checkpoint(
            model,
            ckpt_path,
            bounded_latents=config.optimization.latent_multiple is not None,
        )
        evaluated_weights: Record = {
            "kind": "checkpoint",
            "path": str(ckpt_path),
            "sha256": sha256_file(ckpt_path),
            "updates": saved_updates,
        }
    else:
        evaluated_weights = {
            "kind": "initialization",
            "source_sha256": model.source_sha256,
        }
    result = evaluate_dev(model, dev_corpus, slots=slots, device=config.device)
    return {**result, "evaluated_weights": evaluated_weights}


@dataclass
class _GroupStats:
    records: int = 0
    identities_exact: int = 0
    labels: int = 0
    labels_equal: int = 0
    labels_valid: int = 0
    bit_identical_taps: int = 0
    taps: int = 0
    maximum_relative_l2: float = 0.0
    maximum_absolute: float = 0.0
    reference_windows: list[int] = field(default_factory=lambda: [0] * 15)
    replay_windows: list[int] = field(default_factory=lambda: [0] * 15)

    def add(self, row: Record) -> None:
        self.records += 1
        self.identities_exact += int(row["identities_exact"] is True)
        labels = record(row["labels"])
        self.labels += integer(labels["count"])
        self.labels_equal += integer(labels["equal"])
        self.labels_valid += int(labels["valid"] is True)
        for tap in sequence(row["features"]):
            values = record(tap)
            self.taps += 1
            self.bit_identical_taps += int(values["bit_identical"] is True)
            self.maximum_relative_l2 = max(
                self.maximum_relative_l2, float(cast(float, values["relative_l2"]))
            )
            self.maximum_absolute = max(
                self.maximum_absolute, float(cast(float, values["max_absolute"]))
            )
        windows = record(row["windows"])
        for index, value in enumerate(sequence(windows["reference"])):
            self.reference_windows[index] += integer(value)
        for index, value in enumerate(sequence(windows["replay"])):
            self.replay_windows[index] += integer(value)

    def encode(self) -> Record:
        return {
            "records": self.records,
            "identities_exact": self.identities_exact,
            "labels": self.labels,
            "labels_equal": self.labels_equal,
            "labels_valid_records": self.labels_valid,
            "taps": self.taps,
            "bit_identical_taps": self.bit_identical_taps,
            "maximum_relative_l2": self.maximum_relative_l2,
            "maximum_absolute": self.maximum_absolute,
            "windows_by_labels": {
                "reference": list(self.reference_windows),
                "replay": list(self.replay_windows),
            },
        }


def _compare_tap(
    left: Path, right: Path, left_half: bool, right_half: bool, count: int, hidden: int, rows: int
) -> Record:
    lw, rw = (2 if left_half else 4), (2 if right_half else 4)
    if left.stat().st_size != count * hidden * lw or right.stat().st_size != count * hidden * rw:
        raise ValueError("feature geometry differs from token stream")
    identical = left_half == right_half
    error_sq = norm_sq = abs_sum = max_abs = 0.0
    with left.open("rb") as lf, right.open("rb") as rf:
        for start in range(0, count, rows):
            take = min(rows, count - start)
            lb = lf.read(take * hidden * lw)
            rb = rf.read(take * hidden * rw)
            identical = identical and lb == rb
            lv = torch.frombuffer(
                bytearray(lb), dtype=torch.float16 if left_half else torch.float32
            ).double()
            rv = torch.frombuffer(
                bytearray(rb), dtype=torch.float16 if right_half else torch.float32
            ).double()
            delta = rv - lv
            error_sq += float(delta.square().sum())
            norm_sq += float(lv.square().sum())
            abs_sum += float(delta.abs().sum())
            if delta.numel():
                max_abs = max(max_abs, float(delta.abs().max()))
    return {
        "bit_identical": identical,
        "max_absolute": max_abs,
        "mean_absolute": abs_sum / (count * hidden),
        "relative_l2": math.sqrt(error_sq / norm_sq) if norm_sq else 0.0,
    }


def _window_histogram(name: str, metadata: Record) -> tuple[list[int], bool]:
    counts = [0] * 15
    try:
        windows = capture_supervision(name, metadata)
    except ValueError:
        return counts, False
    for window in windows:
        counts[len(window.labels) - 1] += 1
    return counts, True


def _length_band(length: int) -> str:
    lower = 0
    for upper in DEFAULT_BANDS:
        if length < upper:
            return f"{lower}-{upper}"
        lower = upper
    return f"{lower}+"


def _find_file(row: Record, root: Path, filename: str) -> Path | None:
    for item in sequence(row["files"]):
        path = resolve_ref(item, root, verify=False)
        if path.name == filename:
            return path
    return None


def replay_agreement(
    reference_corpus: Path,
    replay_corpus: Path,
    ids: list[str] | None = None,
    *,
    hidden: int = 2560,
    rows: int = 512,
) -> Record:
    ref_path, rep_path = reference_corpus.resolve(), replay_corpus.resolve()
    ref_manifest, rep_manifest = read_json(ref_path), read_json(rep_path)
    if ref_manifest.get("schema") != 1 or rep_manifest.get("schema") != 1:
        raise ValueError("replay_agreement compares corpus-v1 manifests")
    ref_rows = {string(record(v)["id"]): record(v) for v in sequence(ref_manifest["records"])}
    rep_rows = {string(record(v)["id"]): record(v) for v in sequence(rep_manifest["records"])}
    selected = tuple(ids) if ids is not None else tuple(rep_rows)
    if not selected or not set(selected) <= set(rep_rows) or not set(selected) <= set(ref_rows):
        raise ValueError("every compared record needs both a reference and a replay")
    total = _GroupStats()
    groups: dict[str, _GroupStats] = {}
    records: list[Record] = []
    for name in selected:
        ref_row, rep_row = ref_rows[name], rep_rows[name]
        ref_meta_path = resolve_ref(ref_row["metadata"], ref_path.parent, verify=True)
        rep_meta_path = resolve_ref(rep_row["metadata"], rep_path.parent, verify=True)
        ref_meta, rep_meta = read_json(ref_meta_path), read_json(rep_meta_path)
        for meta in (ref_meta, rep_meta):
            if meta.get("feature_semantics") != TAP_SEMANTICS or meta.get("taps") != list(TAPS):
                raise ValueError("replay_agreement compares eight-tap captures")
        replayed = record(rep_meta.get("token_replay", {}))
        stream_path = _find_file(rep_row, rep_path.parent, "token-stream.json")
        stream = read_json(stream_path) if stream_path is not None else {}
        ref_src_path = _find_file(ref_row, ref_path.parent, "source.json")
        rep_src_path = _find_file(rep_row, rep_path.parent, "source.json")
        ref_src = read_json(ref_src_path) if ref_src_path is not None else None
        rep_src = read_json(rep_src_path) if rep_src_path is not None else None
        ref_tokens = tuple(integer(v) for v in sequence(ref_meta["input_tokens"]))
        rep_tokens = tuple(integer(v) for v in sequence(rep_meta["input_tokens"]))
        ref_pos = tuple(integer(v) for v in sequence(ref_meta["logit_positions"]))
        rep_pos = tuple(integer(v) for v in sequence(rep_meta["logit_positions"]))
        ref_labels = tuple(integer(v) for v in sequence(ref_meta["greedy_ids"]))
        rep_labels = tuple(integer(v) for v in sequence(rep_meta["greedy_ids"]))
        checks: dict[str, bool] = {
            "row": all(ref_row.get(k) == rep_row.get(k) for k in ROW_FIELDS),
            "request": record(replayed.get("source_metadata", {})).get("sha256")
            == record(
                record(ref_meta.get("token_replay", {})).get(
                    "source_metadata", file_ref(ref_meta_path)
                )
            ).get("sha256")
            and ref_src == rep_src,
            "tokens": ref_tokens == rep_tokens
            and stream.get("tokens_sha256") == replayed.get("tokens_sha256"),
            "positions": ref_pos == rep_pos,
            "target": ref_meta.get("target_sha256") == rep_meta.get("target_sha256"),
        }
        paired = list(zip(ref_labels, rep_labels, strict=False))
        equal = sum(a == b for a, b in paired)
        first_diff = next((ref_pos[i] for i, (a, b) in enumerate(paired) if a != b), None)
        ref_counts, _ = _window_histogram(name, ref_meta)
        rep_counts, valid = _window_histogram(name, rep_meta)
        ref_half = ref_meta.get("feature_dtype", "float32") == "float16"
        rep_half = rep_meta.get("feature_dtype", "float32") == "float16"
        ref_suf = "f16" if ref_half else "f32"
        rep_suf = "f16" if rep_half else "f32"
        features: list[Record] = []
        if checks["tokens"]:
            for tap in TAPS:
                lf = _find_file(ref_row, ref_path.parent, f"layer-{tap}.{ref_suf}")
                rf = _find_file(rep_row, rep_path.parent, f"layer-{tap}.{rep_suf}")
                if lf is None or rf is None:
                    raise ValueError("agreement requires eight-tap feature files")
                features.append(
                    {"tap": tap}
                    | _compare_tap(lf, rf, ref_half, rep_half, len(ref_tokens), hidden, rows)
                )
        scenario = (
            "session"
            if "supervised_spans" in ref_meta
            else string((ref_src or {}).get("category", ref_row.get("topic") or "unknown"))
        )
        thinking = (ref_src or {}).get("thinking", False) is True
        band_name = _length_band(len(ref_tokens))
        entry: Record = {
            "id": name,
            "checks": cast(Record, checks),
            "identities_exact": all(checks.values()),
            "tokens": len(ref_tokens),
            "band": band_name,
            "session": "supervised_spans" in ref_meta,
            "labels": {
                "count": len(ref_labels),
                "equal": equal if len(ref_labels) == len(rep_labels) else 0,
                "first_difference": first_diff,
                "valid": valid,
            },
            "features": features,
            "windows": {"reference": ref_counts, "replay": rep_counts},
            "scenario": scenario,
            "thinking": thinking,
        }
        records.append(entry)
        total.add(entry)
        key = scenario + ("/thinking" if thinking else "") + "|" + band_name
        groups.setdefault(key, _GroupStats()).add(entry)
    identities = total.identities_exact == total.records
    labels_identical = total.labels_equal == total.labels
    labels_valid = total.labels_valid == total.records
    bit_identical = (
        labels_identical and total.bit_identical_taps == total.taps == total.records * len(TAPS)
    )
    return {
        "status": "compared",
        "reference": file_ref(ref_path),
        "replay": file_ref(rep_path),
        "records": len(records),
        "identities_exact": identities,
        "labels_identical": labels_identical,
        "labels_valid": labels_valid,
        "bit_identical": bit_identical,
        "decision": "refused: identities or labels"
        if not identities or not labels_valid
        else "bit-identical"
        if bit_identical
        else "values differ: matched training and serving check required",
        "summary": total.encode(),
        "groups": {k: g.encode() for k, g in sorted(groups.items())},
        "details": records,
    }
