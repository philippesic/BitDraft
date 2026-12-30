import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, cast

from bitdraft.io import (
    Record,
    boolean,
    canonical_json,
    integer,
    number,
    read_json,
    record,
    resolve_ref,
    sha256_bytes,
    sha256_file,
    string,
)

PARAMETER_GROUPS = ("sign", "scale", "midpoint", "gain", "clip", "norm")
FEED_FORWARD_GROUP = "feed_forward"
PLAIN_GROUPS = ("norm", FEED_FORWARD_GROUP)
MAXIMUM_SLOTS = 16
ROW_COPIES = 15.0
ROW_TOKEN_COPIES = 1.25
CONTEXT_COPIES = 1.0
BinaryMode = Literal["reference", "guarded", "recompute"]


class Shape(Protocol):
    @property
    def hidden(self) -> int: ...
    @property
    def intermediate(self) -> int: ...
    @property
    def heads(self) -> int: ...
    @property
    def layers(self) -> int: ...
    @property
    def slots(self) -> int: ...
    @property
    def taps(self) -> int: ...


def project_root(start: Path | None = None) -> Path:
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def qualified_runtime_env(slots: int, *, speculative: bool = True) -> dict[str, str]:
    if type(slots) is not int or slots < 1:
        raise ValueError("positive slot count required")
    env: dict[str, str] = {
        "BITDRAFT_GPU_TOP1": "1",
        "BITDRAFT_PREFILL": "1",
        "BITDRAFT_VECTOR": "1",
        "BITDRAFT_ADAPT_DEPTH": "0",
        "BITDRAFT_FA_WIDE": "0",
        "BITDRAFT_CG_CACHE": "0",
    }
    if slots > 1:
        env.update(
            {
                "BITDRAFT_WIDE_MMVQ": "34",
                "BITDRAFT_WIDE_MMVQ_MIN": "9",
                "BITDRAFT_WIDE_Q6K": "3",
                "BITDRAFT_WIDE_NVFP4_3W": "2",
                "BITDRAFT_WIDE_SPLIT_SMALL": "1",
                "BITDRAFT_Q8_REUSE": "1",
                "BITDRAFT_BATCH_PACK": "1",
                "BITDRAFT_RS_OPT": "1",
            }
        )
        if speculative:
            env.update(
                {
                    "BITDRAFT_PACK_DRAFT": "1",
                    "BITDRAFT_PACK_PROCESS": "1",
                    "BITDRAFT_PACK_W1WIDE": "2",
                    "BITDRAFT_PACK_SHORTLIST": "1",
                    "BITDRAFT_PACK_FA_CONSISTENT": "1",
                    "BITDRAFT_PACK_WSP_CONSISTENT": "1",
                }
            )
    return env


def native_environment(
    libraries: Path,
    device: str = "cuda",
    consistent: int = 32,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    if device not in {"cpu", "cuda"}:
        raise ValueError("native device must be cpu or cuda")
    env = {
        key: value
        for key, value in os.environ.items()
        if key == "CUDA_CACHE_PATH"
        or not key.startswith(("GGML_", "W1A8_", "LLAMA_", "CUDA_", "LD_", "OMP_"))
    }
    env["LD_LIBRARY_PATH"] = str(libraries)
    env["CUDA_VISIBLE_DEVICES"] = "0" if device == "cuda" else ""
    env["OMP_NUM_THREADS"] = "4"
    if consistent >= 0:
        env["GGML_CUDA_DECODE_CONSISTENT"] = str(consistent)
    if extra_env is not None:
        env.update(extra_env)
    return env


@dataclass(frozen=True)
class Grouping:
    max_windows: int = 32
    activation_bytes: int = 3 * 1024**3
    device_bytes: int = 14 * 1024**3
    logical_windows: int | None = None

    def __post_init__(self) -> None:
        if type(self.max_windows) is not int or not 1 <= self.max_windows <= 64:
            raise ValueError("windows per update must be between 1 and 64")
        if type(self.activation_bytes) is not int or self.activation_bytes < 1:
            raise ValueError("positive activation byte budget required")
        if type(self.device_bytes) is not int or self.device_bytes < self.activation_bytes:
            raise ValueError("device memory limit must cover the activation budget")
        if self.logical_windows is not None and (
            type(self.logical_windows) is not int or not 1 <= self.logical_windows <= 128
        ):
            raise ValueError("logical_windows must be between 1 and 128")

    def windows(self, shape: Shape, context: int, slots: int | None = None) -> int:
        if type(context) is not int or context < 0:
            raise ValueError("nonnegative context length required")
        block = shape.slots if slots is None else slots
        if type(block) is not int or not 1 <= block <= shape.slots:
            raise ValueError("block size must be between 1 and model slots")
        row = ROW_COPIES * (shape.hidden + shape.intermediate) * shape.layers
        row += ROW_TOKEN_COPIES * shape.heads * shape.layers * context
        shared = CONTEXT_COPIES * (shape.taps + shape.layers) * shape.hidden * context
        available = int((self.activation_bytes - 4 * shared) // (4 * block * row))
        return max(1, min(self.max_windows * shape.slots // block, available))

    def admit_device(self, frozen_bytes: int, trained_bytes: int, retained_bytes: int = 0) -> int:
        if any(type(v) is not int or v < 0 for v in (frozen_bytes, trained_bytes, retained_bytes)):
            raise ValueError("nonnegative resident byte counts required")
        demand = frozen_bytes + 4 * trained_bytes + retained_bytes + self.activation_bytes
        if demand > self.device_bytes:
            raise ValueError(
                f"resident state ({demand} bytes) exceeds device_bytes ({self.device_bytes})"
            )
        return demand

    def encode(self) -> Record:
        out: Record = {
            "max_windows": self.max_windows,
            "activation_bytes": self.activation_bytes,
            "device_bytes": self.device_bytes,
        }
        if self.logical_windows is not None:
            out["logical_windows"] = self.logical_windows
        return out


def default_step_sizes() -> dict[str, float]:
    return {
        "sign": 4e-3,
        "scale": 1e-5,
        "midpoint": 1e-5,
        "gain": 1e-5,
        "clip": 1e-5,
        "norm": 1e-5,
    }


def plain_step_sizes() -> dict[str, float]:
    return {"norm": 1e-5, FEED_FORWARD_GROUP: 3e-5}


@dataclass(frozen=True)
class Schedule:
    decay: Literal["constant", "cosine"] = "cosine"
    warmup_updates: int = 0
    start_update: int = 0
    final_update: int | None = None

    def __post_init__(self) -> None:
        if self.decay not in ("constant", "cosine"):
            raise ValueError("schedule decay must be constant or cosine")
        if any(type(v) is not int or v < 0 for v in (self.warmup_updates, self.start_update)):
            raise ValueError("schedule start and warm-up must be nonnegative integers")
        if self.decay == "constant" and self.final_update is not None:
            raise ValueError("constant schedule cannot set final_update")
        if self.decay == "cosine" and (
            type(self.final_update) is not int
            or self.final_update <= self.start_update + self.warmup_updates
        ):
            raise ValueError(
                "cosine schedule requires final_update > start_update + warmup_updates"
            )

    def multiplier(self, updates: int) -> float:
        if type(updates) is not int or updates < self.start_update:
            raise ValueError("update precedes schedule start")
        elapsed = updates - self.start_update
        if elapsed < self.warmup_updates:
            return (elapsed + 1) / self.warmup_updates
        if self.final_update is None:
            return 1.0
        span = self.final_update - self.start_update - self.warmup_updates
        progress = (elapsed - self.warmup_updates) / span
        if progress >= 1:
            raise ValueError("update reached or exceeded schedule final_update")
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def encode(self) -> Record:
        return {
            "decay": self.decay,
            "warmup_updates": self.warmup_updates,
            "start_update": self.start_update,
            "final_update": self.final_update,
        }


@dataclass(frozen=True)
class Optimization:
    step_sizes: dict[str, float] = field(default_factory=default_step_sizes)
    schedule: Schedule = field(default_factory=lambda: Schedule(decay="constant"))
    latent_multiple: float | None = 3.0

    def __post_init__(self) -> None:
        if set(self.step_sizes) not in (set(PARAMETER_GROUPS), set(PLAIN_GROUPS)) or any(
            type(v) is not float or not math.isfinite(v) or v <= 0 for v in self.step_sizes.values()
        ):
            raise ValueError("positive finite step sizes required for every parameter group")
        if self.latent_multiple is not None and (
            type(self.latent_multiple) is not float
            or not math.isfinite(self.latent_multiple)
            or self.latent_multiple <= 0
        ):
            raise ValueError("latent_multiple must be positive and finite")
        if self.plain and self.latent_multiple is not None:
            raise ValueError("plain feed-forward tables have no sign latents to bound")

    @property
    def plain(self) -> bool:
        return FEED_FORWARD_GROUP in self.step_sizes

    @property
    def groups(self) -> tuple[str, ...]:
        return PLAIN_GROUPS if self.plain else PARAMETER_GROUPS

    def encode(self) -> Record:
        latent: Record = (
            {"kind": "raw"}
            if self.latent_multiple is None
            else {"kind": "row", "multiple": self.latent_multiple}
        )
        return {
            "step_sizes": dict(self.step_sizes),
            "schedule": self.schedule.encode(),
            "latent_scale": latent,
        }


@dataclass(frozen=True)
class Features:
    scale: Literal["learned", "fixed"] = "learned"
    clip: Literal["learned", "fixed"] = "learned"
    gain: Literal["learned", "off"] = "learned"
    midpoint: Literal["learned", "off"] = "learned"

    def __post_init__(self) -> None:
        if (
            self.scale not in ("learned", "fixed")
            or self.clip not in ("learned", "fixed")
            or self.gain not in ("learned", "off")
            or self.midpoint not in ("learned", "off")
        ):
            raise ValueError("invalid feature switches")

    @property
    def untrained(self) -> frozenset[str]:
        return frozenset(
            name
            for name, val in (
                ("scale", self.scale),
                ("clip", self.clip),
                ("gain", self.gain),
                ("midpoint", self.midpoint),
            )
            if val != "learned"
        )

    @property
    def off(self) -> frozenset[str]:
        return frozenset(
            name for name, val in (("gain", self.gain), ("midpoint", self.midpoint)) if val == "off"
        )

    def encode(self) -> Record:
        return {
            "scale": self.scale,
            "clip": self.clip,
            "gain": self.gain,
            "midpoint": self.midpoint,
        }


@dataclass(frozen=True)
class Distillation:
    alpha: float = 0.0
    temperature: float = 1.0
    top_k: int = 64

    def __post_init__(self) -> None:
        if (
            type(self.alpha) is not float
            or not math.isfinite(self.alpha)
            or not 0.0 <= self.alpha <= 1.0
        ):
            raise ValueError("distillation alpha must be finite in [0, 1]")
        if (
            type(self.temperature) is not float
            or not math.isfinite(self.temperature)
            or self.temperature <= 0.0
        ):
            raise ValueError("distillation temperature must be positive and finite")
        if type(self.top_k) is not int or not 1 <= self.top_k <= 64:
            raise ValueError("distillation top_k must be between 1 and 64")

    @property
    def active(self) -> bool:
        return self.alpha > 0.0

    def encode(self) -> Record:
        return {
            "alpha": self.alpha,
            "temperature": self.temperature,
            "top_k": self.top_k,
        }


@dataclass(frozen=True)
class Sample:
    sequences: int
    windows: int
    seed: int

    def __post_init__(self) -> None:
        if (
            type(self.sequences) is not int
            or not 1 <= self.sequences <= 64
            or type(self.windows) is not int
            or not 1 <= self.windows <= 32
            or type(self.seed) is not int
            or self.seed < 0
        ):
            raise ValueError("sample needs 1-64 sequences, 1-32 windows each, seed >= 0")

    def encode(self) -> Record:
        return {"sequences": self.sequences, "windows": self.windows, "seed": self.seed}


@dataclass(frozen=True)
class TrainConfig:
    source: Path
    baseline: Path
    vocabulary: Path
    corpus: Path
    output: Path
    mode: Literal["fresh", "resume", "continue", "branch"] = "fresh"
    parent: Path | None = None
    device: Literal["cpu", "cuda"] = "cuda"
    seed: int = 8101
    updates: int = 1000
    slots: int = 4
    min_labels: int = 15
    allow_tails: bool = False
    plain: bool = False
    table_quantizer: Path | None = None
    grouping: Grouping = field(default_factory=Grouping)
    optimization: Optimization = field(default_factory=Optimization)
    features: Features = field(default_factory=Features)
    calibration: Sample | None = None
    dev_corpus: Path | None = None
    dev_every: int = 0
    checkpoint_every: int = 1000
    keep_checkpoints: int = 2
    log_every: int = 100
    telemetry: bool = True
    initial_export: bool = False
    geometry: Record | None = None
    binary_update: BinaryMode = "reference"
    calibration_corpus: Path | None = None
    distillation: Distillation | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("fresh", "resume", "continue", "branch"):
            raise ValueError("mode must be fresh, resume, continue, or branch")
        if self.mode != "fresh" and self.parent is None:
            raise ValueError("resume, continue, and branch require a parent checkpoint")
        if not 2 <= self.slots <= MAXIMUM_SLOTS:
            raise ValueError("slots must be between 2 and 16")
        if not 1 <= self.min_labels <= 15:
            raise ValueError("min_labels must be between 1 and 15")
        if self.updates < 1:
            raise ValueError("updates must be positive")
        if self.plain != self.optimization.plain:
            raise ValueError("plain mode must match optimization step_sizes")
        if self.calibration_corpus is not None and self.calibration is None:
            raise ValueError("separate calibration corpus requires a calibration sample")
        if self.plain and self.calibration is not None:
            raise ValueError("plain 4-bit control does not use binary calibration")
        if self.binary_update not in ("reference", "guarded", "recompute"):
            raise ValueError("binary_update must be reference, guarded, or recompute")
        if self.binary_update != "reference" and self.optimization.latent_multiple is None:
            raise ValueError("accelerated updates require bounded binary latents")

    def recipe_hash(self) -> str:
        payload: Record = {
            "plain": self.plain,
            "slots": self.slots,
            "min_labels": self.min_labels,
            "allow_tails": self.allow_tails,
            "seed": self.seed,
            "grouping": self.grouping.encode(),
            "optimization": self.optimization.encode(),
            "features": self.features.encode(),
            "calibration": None if self.calibration is None else self.calibration.encode(),
            "geometry": self.geometry,
        }
        if self.calibration_corpus is not None:
            payload["calibration_corpus"] = sha256_file(self.calibration_corpus)
        if self.binary_update != "reference":
            payload["binary_update"] = self.binary_update
        if self.distillation is not None and self.distillation.active:
            payload["distillation"] = self.distillation.encode()
        return sha256_bytes(canonical_json(payload))

    @classmethod
    def from_file(cls, path: Path, output: Path | None = None) -> "TrainConfig":
        raw = read_json(path)
        base = path.resolve().parent
        mode_str = string(raw.get("mode", "fresh"))
        if mode_str not in ("fresh", "resume", "continue", "branch"):
            raise ValueError(f"unsupported mode: {mode_str}")
        mode: Literal["fresh", "resume", "continue", "branch"] = (
            "fresh"
            if mode_str == "fresh"
            else "resume"
            if mode_str == "resume"
            else "continue"
            if mode_str == "continue"
            else "branch"
        )
        device_str = string(raw.get("device", "cuda"))
        if device_str not in ("cpu", "cuda"):
            raise ValueError(f"unsupported device: {device_str}")
        device: Literal["cpu", "cuda"] = "cpu" if device_str == "cpu" else "cuda"
        plain = raw.get("feed_forward") == "plain" or raw.get("plain") is True
        grouping_raw = record(raw["grouping"]) if "grouping" in raw else {}
        logical = (
            integer(raw["logical_windows"])
            if "logical_windows" in raw and raw["logical_windows"] is not None
            else integer(grouping_raw["logical_windows"])
            if "logical_windows" in grouping_raw and grouping_raw["logical_windows"] is not None
            else None
        )
        grouping = Grouping(
            max_windows=integer(grouping_raw.get("max_windows", 32)),
            activation_bytes=integer(grouping_raw.get("activation_bytes", 3 * 1024**3)),
            device_bytes=integer(grouping_raw.get("device_bytes", 14 * 1024**3)),
            logical_windows=logical,
        )
        if "optimization" in raw:
            opt_raw = record(raw["optimization"])
            sched_raw = record(opt_raw["schedule"])
            decay_raw = string(sched_raw["decay"])
            decay: Literal["constant", "cosine"] = "cosine" if decay_raw == "cosine" else "constant"
            sched = Schedule(
                decay=decay,
                warmup_updates=integer(sched_raw["warmup_updates"]),
                start_update=integer(sched_raw["start_update"]),
                final_update=(
                    None
                    if sched_raw["final_update"] is None
                    else integer(sched_raw["final_update"])
                ),
            )
            latent_raw = record(opt_raw["latent_scale"])
            latent_mult = None if latent_raw["kind"] == "raw" else number(latent_raw["multiple"])
            opt = Optimization(
                step_sizes={k: number(v) for k, v in record(opt_raw["step_sizes"]).items()},
                schedule=sched,
                latent_multiple=latent_mult,
            )
        else:
            opt = Optimization(
                step_sizes=plain_step_sizes() if plain else default_step_sizes(),
                schedule=Schedule(decay="constant"),
                latent_multiple=None if plain else 3.0,
            )
        feat_raw = record(raw["features"]) if "features" in raw else {}
        features = Features(
            scale="fixed" if feat_raw.get("scale") == "fixed" else "learned",
            clip="fixed" if feat_raw.get("clip") == "fixed" else "learned",
            gain="off" if feat_raw.get("gain") == "off" else "learned",
            midpoint="off" if feat_raw.get("midpoint") == "off" else "learned",
        )
        cal: Sample | None = None
        if raw.get("calibration") is not None:
            cal_raw = record(raw["calibration"])
            s_raw = record(cal_raw["sample"]) if "sample" in cal_raw else cal_raw
            cal = Sample(
                sequences=integer(s_raw["sequences"]),
                windows=integer(s_raw["windows"]),
                seed=integer(s_raw["seed"]),
            )
        slots = integer(raw.get("slots", 4))
        if "blocks" in raw:
            slot_map = record(record(raw["blocks"])["slots"])
            if len(slot_map) != 1:
                raise ValueError("only fixed block size is supported")
            slots = int(next(iter(slot_map)))
        updates = (
            integer(record(raw["budget"])["updates"])
            if "budget" in raw
            else integer(raw.get("updates", 1000))
        )
        baseline_raw = raw.get("baseline", raw.get("frozen_baseline", raw["source"]))
        dev_raw = raw.get("dev_corpus")
        dev_every = integer(raw.get("dev_every", 0))
        if "development" in raw and raw["development"] is not None:
            dev_cfg = record(raw["development"])
            dev_raw = dev_cfg["corpus"]
            dev_every = integer(dev_cfg.get("cadence_updates", dev_cfg.get("every", 0)))
        out_path = (
            output.resolve()
            if output is not None
            else resolve_ref(raw["output"], base)
            if "output" in raw
            else (base / "run-output").resolve()
        )
        distillation: Distillation | None = None
        if raw.get("distillation") is not None:
            d_raw = record(raw["distillation"])
            distillation = Distillation(
                alpha=number(d_raw.get("alpha", 0.0)),
                temperature=number(d_raw.get("temperature", 1.0)),
                top_k=integer(d_raw.get("top_k", 64)),
            )
        return cls(
            source=resolve_ref(raw["source"], base, verify=True),
            baseline=resolve_ref(baseline_raw, base, verify=True),
            vocabulary=resolve_ref(raw["vocabulary"], base, verify=True),
            corpus=resolve_ref(raw["corpus"], base, verify=True),
            output=out_path,
            mode=mode,
            parent=None
            if raw.get("parent") is None
            else resolve_ref(raw["parent"], base, verify=True),
            device=device,
            seed=integer(raw.get("seed", 8101)),
            updates=updates,
            slots=slots,
            min_labels=integer(raw.get("min_labels", 15)),
            allow_tails=boolean(raw["allow_tails"]) if "allow_tails" in raw else False,
            plain=plain,
            table_quantizer=(
                None
                if raw.get("table_quantizer") is None
                else resolve_ref(raw["table_quantizer"], base, verify=True)
            ),
            grouping=grouping,
            optimization=opt,
            features=features,
            calibration=cal,
            calibration_corpus=resolve_ref(raw["calibration_corpus"], base, verify=True)
            if "calibration_corpus" in raw
            else None,
            dev_corpus=None if dev_raw is None else resolve_ref(dev_raw, base, verify=True),
            dev_every=dev_every,
            checkpoint_every=integer(raw.get("checkpoint_every", 1000)),
            keep_checkpoints=integer(raw.get("keep_checkpoints", 2)),
            log_every=integer(raw.get("log_every", 100)),
            telemetry=boolean(raw["telemetry"]) if "telemetry" in raw else True,
            initial_export=boolean(raw["initial_export"]) if "initial_export" in raw else False,
            geometry=record(raw["geometry"]) if raw.get("geometry") is not None else None,
            binary_update=cast(BinaryMode, string(raw.get("binary_update", "reference"))),
            distillation=distillation,
        )


def fixed_slot_environment() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key.startswith("BITDRAFT_")}
