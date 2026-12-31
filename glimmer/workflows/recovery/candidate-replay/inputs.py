import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from bitdraft.model.gguf_io import open_gguf

HERE = Path(__file__).resolve().parent
R = HERE.parent
RAW = R / "raw-head/v1/w1a8-Q4_K.gguf"
RAW_SHA = "04dbe552e48b72f8039b7ef84b02493a2f58b89ef75f9b8467e3544e80792f71"
TABLES = {
    "model.language_model.embed_tokens": "ae60ce82061b2564a2d5d86a59d632f923611f5e23f902687a679530888dcf13",
    "lm_head": "a27ee7b42185f1a66a759765ae1b0ac56465c31cd5562d76394132d4f4a0a608",
}
TABLE_ID = hashlib.sha256(json.dumps(TABLES, sort_keys=True).encode()).hexdigest()
INDEX = R / "selector-cuda/index.json"
V, W = 202048, 6656


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(path, expected=None):
    require(path.is_file() and path.suffix == ".gguf", "expected a local .gguf file")
    digest = sha(path)
    require(not expected or digest == expected, "candidate SHA-256 mismatch")
    require(digest != RAW_SHA, "candidate is the raw control")
    with open_gguf(RAW) as raw, open_gguf(path) as c:
        require(c.fields["GGUF.version"].contents() == 3, "require GGUF v3")
        for k, field in raw.fields.items():
            if k.startswith(("GGUF.", "control.")):
                continue
            item = c.fields.get(k)
            require(item and item.types == field.types, f"missing or mistyped {k}")
            if k.endswith(".w1ax.clip"):
                v = item.contents()
                require(math.isfinite(v) and v > 0, f"invalid {k}")
                if "ffn_gate" in k:
                    require(
                        v == c.fields[k.replace("ffn_gate", "ffn_up")].contents(),
                        "gate/up clip mismatch",
                    )
            elif k == "dflash.w1ax.config_hash":
                require(re.fullmatch("[a-f0-9]{64}", item.contents()), "invalid config hash")
            else:
                require(item.raw_kv == field.raw_kv, f"incompatible {k}")
        for k in c.fields.keys() - raw.fields.keys():
            require(
                k.startswith(("control.", "general.name", "general.description")), f"unexpected {k}"
            )
        for k, pin in (
            ("control.tables_sha256", TABLE_ID),
            ("control.source_gguf_sha256", RAW_SHA),
            ("control.source_sha256", raw.fields["control.source_sha256"].contents()),
        ):
            if k in c.fields:
                require(c.fields[k].contents() == pin, f"mismatched {k}")
        tensors = {t.name: t for t in raw.tensors}
        require(len(c.tensors) == len(tensors) == 121, "require 121 shared-head tensors")
        offset = c.data_offset
        for t in sorted(c.tensors, key=lambda x: x.data_offset):
            a = tensors.get(t.name)
            require(
                a and a.tensor_type == t.tensor_type and np.array_equal(t.shape, a.shape),
                f"wrong tensor name, shape or type at {t.name}",
            )
            require(t.data_offset == offset, f"noncanonical layout at {t.name}")
            offset += (t.n_bytes + 31) // 32 * 32
            x = t.data
            if t.tensor_type.name == "F32":
                require(np.isfinite(x).all(), f"nonfinite {t.name}")
                if t.name.endswith("w1ax_gain"):
                    require(x.min() > 0, f"nonpositive {t.name}")
                if t.name.endswith("w1a1_scale"):
                    require(x.min() >= 0, f"negative {t.name}")
            elif t.tensor_type.name == "BF16":
                require(not np.any((x.view("<u2") & 0x7F80) == 0x7F80), f"nonfinite {t.name}")
            elif t.tensor_type.name == "Q4_K":
                require(
                    np.isfinite(x.reshape(-1, 144)[:, :4].view("<f2")).all(),
                    f"invalid {t.name} scale",
                )
        require(offset == path.stat().st_size, "unexpected trailing bytes")
    return digest


if __name__ == "__main__":
    try:
        print(validate(Path(sys.argv[1]), sys.argv[2]))
    except Exception as exc:
        sys.exit(f"Rejected candidate ({type(exc).__name__}) {exc}")
