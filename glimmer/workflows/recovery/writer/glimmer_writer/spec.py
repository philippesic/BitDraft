from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from bitdraft.io import Record, integer, sequence, sha256_file, string

GLIMMER_ARCHITECTURE = "muse-glimmer"
GLIMMER_NUM_LAYERS = 52
GLIMMER_HIDDEN_SIZE = 6656
GLIMMER_INTERMEDIATE_SIZE = 19968
GLIMMER_VOCAB_SIZE = 202048
GLIMMER_SLIDING_WINDOW = 2048
GLIMMER_OUTPUT_MULTIPLIER = 0.19611613513818404
GLIMMER_LOGIT_SOFTCAPPING = 20.0
GLIMMER_TARGET_RMS_EPS = 1e-5
GLIMMER_DFLASH_NORM_EPS = 1e-5

# HF Transformers records 0-based layer OUTPUTS; llama.cpp/GGUF records 0-based pre-block INPUTS (+1).
GLIMMER_HF_TARGET_LAYER_IDS: tuple[int, ...] = (1, 13, 25, 37, 49)
GLIMMER_GGUF_TAPS: tuple[int, ...] = (2, 14, 26, 38, 50)
GLIMMER_TAP_SEMANTICS = "zero_based_pre_block_input_all_tokens"
GLIMMER_FUSED_SEMANTICS = "fused_pre_encoder_norm_v1"
GLIMMER_RAW_5TAP_SEMANTICS = "five_tap_concat_pre_block_input_v1"

GLIMMER_TEMPLATE_SHA256 = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
GLIMMER_REASONING_EFFORTS: dict[str, int] = {
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}
GLIMMER_DEFAULT_CUTOFF_DATE = "2026-02-28"

# Verified from Muse-Glimmer-1.5-30B GGUF metadata (artifacts/minimal/glimmer/glimmer-verify.log).
GLIMMER_SPECIAL_TOKENS: dict[str, int] = {
    "<|begin_of_text|>": 200000,
    "<|end_of_text|>": 200001,
    "<|eom|>": 200007,
    "<|eot|>": 200008,
    "<|finetune_right_pad|>": 200018,
    "<|start|>": 200022,
    "<|message|>": 200023,
    "<|image_start|>": 200080,
    "<|vid_start|>": 200082,
    "<|video|>": 200091,
    "<|patch|>": 200092,
    "<|dflash_mask|>": 201818,
}

# <|eot|> and <|end_of_text|> end a turn; <|eom|> separates interior assistant messages (e.g. to=self -> to=user).
GLIMMER_EOG_IDS: frozenset[int] = frozenset({200001, 200008})
GLIMMER_INTERIOR_CONTROL_IDS: frozenset[int] = frozenset({200007, 200022, 200023})
GLIMMER_FORBIDDEN_ANSWER_IDS: frozenset[int] = frozenset(
    {
        200000,  # <|begin_of_text|>
        200018,  # <|finetune_right_pad|>
        200080,  # <|image_start|>
        200082,  # <|vid_start|>
        200091,  # <|video|>
        200092,  # <|patch|>
        201818,  # DFlash2 mask token
    }
)

# Development-only GSQ-RCO low-bit GGUF hashes from artifacts/minimal/glimmer/pins.json.
# Strictly prohibited for training answers, replay, calibration, or scale fitting.
FORBIDDEN_DEV_TARGET_SHA256S: frozenset[str] = frozenset(
    {
        "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762",  # IQ3_XXS
        "646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5",  # IQ3_S
        "fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0",  # IQ2_S
        "06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484",  # IQ2_XS
    }
)
_FORBIDDEN_TARGET_RE = re.compile(r"(?:^|[^a-z0-9])(iq[123](?:_[a-z0-9]+)?|gsq[-_]?rco)(?:$|[^a-z0-9])")
ALLOWED_TRAINING_PRECISIONS: frozenset[str] = frozenset({"nvfp4", "bf16", "fp8", "synthetic-nvfp4"})


@dataclass(frozen=True)
class GlimmerGeometry:
    architecture: str = GLIMMER_ARCHITECTURE
    num_layers: int = GLIMMER_NUM_LAYERS
    hidden_size: int = GLIMMER_HIDDEN_SIZE
    vocab_size: int = GLIMMER_VOCAB_SIZE
    hf_taps: tuple[int, ...] = GLIMMER_HF_TARGET_LAYER_IDS
    gguf_taps: tuple[int, ...] = GLIMMER_GGUF_TAPS
    group_size: int = 128

    def __post_init__(self) -> None:
        if self.num_layers < 2 or self.hidden_size < 1 or self.vocab_size < 1:
            raise ValueError("invalid Glimmer geometry dimensions")
        if self.group_size < 1 or self.hidden_size % self.group_size != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by group_size ({self.group_size})"
            )
        expected_gguf = hf_to_gguf_taps(self.hf_taps, num_layers=self.num_layers)
        if self.gguf_taps != expected_gguf:
            raise ValueError(
                f"gguf_taps {self.gguf_taps} disagree with hf_taps+1 {expected_gguf}"
            )

    @property
    def num_taps(self) -> int:
        return len(self.gguf_taps)

    @property
    def concat_width(self) -> int:
        return self.num_taps * self.hidden_size

    def to_record(self) -> Record:
        return {
            "architecture": self.architecture,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "hf_target_layer_ids": list(self.hf_taps),
            "gguf_taps": list(self.gguf_taps),
            "tap_offset": 1,
            "group_size": self.group_size,
            "concat_width": self.concat_width,
        }


def hf_to_gguf_taps(
    hf_taps: tuple[int, ...] | list[int],
    *,
    num_layers: int = GLIMMER_NUM_LAYERS,
) -> tuple[int, ...]:
    vals = tuple(integer(v) for v in hf_taps)
    if not vals or tuple(sorted(set(vals))) != vals:
        raise ValueError("HF target_layer_ids must be strictly increasing and non-empty")
    if vals[0] < 0 or vals[-1] >= num_layers - 1:
        raise ValueError(
            f"HF target_layer_ids {vals} must satisfy 0 <= id <= {num_layers - 2} so id+1 is a valid pre-block input"
        )
    return tuple(v + 1 for v in vals)


def gguf_to_hf_taps(
    gguf_taps: tuple[int, ...] | list[int],
    *,
    num_layers: int = GLIMMER_NUM_LAYERS,
) -> tuple[int, ...]:
    vals = tuple(integer(v) for v in gguf_taps)
    if not vals or tuple(sorted(set(vals))) != vals:
        raise ValueError("GGUF target_layers must be strictly increasing and non-empty")
    if vals[0] < 1 or vals[-1] >= num_layers:
        raise ValueError(
            f"GGUF target_layers {vals} must satisfy 1 <= layer <= {num_layers - 1}"
        )
    return tuple(v - 1 for v in vals)


def validate_glimmer_taps(
    taps: object,
    *,
    expected: tuple[int, ...] = GLIMMER_GGUF_TAPS,
    hf_forbidden: tuple[int, ...] = GLIMMER_HF_TARGET_LAYER_IDS,
) -> tuple[int, ...]:
    items = list(taps) if isinstance(taps, tuple) else sequence(taps)
    vals = tuple(integer(v) for v in items)
    if vals == hf_forbidden and vals != expected:
        raise ValueError(
            f"off-by-one Glimmer layer taps {list(vals)}: HF target_layer_ids are 0-based layer "
            f"outputs; GGUF pre-block input taps must be {list(expected)} (HF + 1)"
        )
    if vals != expected:
        raise ValueError(
            f"unexpected Glimmer pre-block input taps {list(vals)}; expected {list(expected)}"
        )
    return vals


def validate_non_iq3_target(
    *,
    target_path: Path | None = None,
    target_sha256: str | None = None,
    target_precision: str = "nvfp4",
    target_name: str | None = None,
    allow_synthetic: bool = False,
) -> str:
    precision = string(target_precision).strip().lower()
    if precision not in ALLOWED_TRAINING_PRECISIONS:
        raise ValueError(
            f"refusing target_precision={target_precision!r}: IQ3/IQ2/IQ1 are dev-only; "
            f"allowed training/data/calibration precisions are {sorted(ALLOWED_TRAINING_PRECISIONS)}"
        )
    if precision == "synthetic-nvfp4" and not allow_synthetic:
        raise ValueError("synthetic-nvfp4 target is permitted only in explicit synthetic CPU tests")

    digest = target_sha256
    if target_path is not None:
        if _FORBIDDEN_TARGET_RE.search(target_path.name.lower()):
            raise ValueError(
                f"refusing development-only quantized target {target_path.name!r}: "
                "never use IQ3/IQ2/IQ1/GSQ-RCO for training, data, replay, or calibration"
            )
        if digest is None and target_path.is_file():
            digest = sha256_file(target_path)

    if target_name is not None and _FORBIDDEN_TARGET_RE.search(target_name.lower()):
        raise ValueError(
            f"refusing development-only target name {target_name!r}: "
            "never use IQ3/IQ2/IQ1/GSQ-RCO for training, data, replay, or calibration"
        )

    if digest is not None:
        norm_digest = string(digest).strip().lower()
        if norm_digest in FORBIDDEN_DEV_TARGET_SHA256S:
            raise ValueError(
                f"refusing pinned development-only IQ3/IQ2 target sha256 {norm_digest}: "
                "use official NVFP4 for training answers, replay, calibration, and labels"
            )
        return norm_digest
    raise ValueError("target_sha256 or existing target_path is required for target verification")
