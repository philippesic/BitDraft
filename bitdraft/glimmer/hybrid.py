from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO, cast

from gguf.gguf_writer import WriterState

from bitdraft.io import Record, sha256_file
from bitdraft.model.gguf_io import FastGGUFWriter, FastTensor, open_gguf

PROJECTIONS = {"down": ("down",), "up_down": ("up", "down"), "last": ("gate", "up", "down")}
PROFILE = "dflash.w1ax.profile"
TENSORS = "dflash.w1ax.tensors"


def _packed(weights: set[str]) -> set[str]:
    return {
        name.removesuffix("weight") + suffix
        for name in weights
        for suffix in ("w1a1_packed", "w1a1_scale", "w1ax_midpoint", "w1ax_gain")
        if suffix != "w1ax_gain" or not name.endswith("_up.weight")
    }


def _same(a: FastTensor, b: FastTensor) -> bool:
    return (
        a.name == b.name
        and a.tensor_type == b.tensor_type
        and a.shape.tolist() == b.shape.tolist()
        and hashlib.sha256(a.data.data).digest() == hashlib.sha256(b.data.data).digest()
    )


def export_hybrid(binary: Path, matched: Path, output: Path, part: str = "down") -> Record:
    if part not in PROJECTIONS:
        raise ValueError("unknown final FFN projection")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    dense = {f"blk.4.ffn_{name}.weight" for name in PROJECTIONS[part]}
    weights = {f"blk.{i}.ffn_{name}.weight" for i in range(5) for name in PROJECTIONS["last"]}
    names = sorted(weights - dense)
    profile = f"dflash2_ffn{len(names)}_q4k_{part}"
    with open_gguf(binary) as w, open_gguf(matched) as q:
        ws = {t.name: t for t in w.tensors}
        qs = {t.name: t for t in q.tensors}
        common = ws.keys() & qs.keys()
        if (
            len(common) != 66
            or ws.keys() - common != _packed(weights)
            or qs.keys() - common != weights
            or any(qs[n].tensor_type.name != "Q4_K" for n in weights)
            or any(not _same(ws[n], qs[n]) for n in common)
        ):
            raise ValueError("expected matched Glimmer W1A8 and Q4_K tensor sets")
        if (
            w.fields[PROFILE].contents() != "dflash2_ffn15"
            or w.fields[TENSORS].contents() != sorted(weights)
            or w.fields["dflash.w1ax.private_head"].contents() is not False
            or any(w.fields[n[:-6] + "w1ax.bits"].contents() != 8 for n in weights)
            or any(
                model.fields["general.architecture"].contents() != "dflash"
                or model.fields["dflash.logit_scale"].contents() != 0
                or model.fields["dflash.final_logit_softcapping"].contents() != 0
                or model.fields["dflash.selector_softcap_after_correction"].contents() is not False
                for model in (w, q)
            )
        ):
            raise ValueError("expected unscaled shared-head DFlash 2 controls")
        recipe = dict(
            profile=profile, packed=names, w1=sha256_file(binary), q4=sha256_file(matched)
        )
        config = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        drop = {n[:-6] + "w1ax." + k for n in dense for k in ("bits", "mode", "clip")}
        writer = FastGGUFWriter(None, "dflash")
        writer.copy_fields(w, skip=drop | {"general.architecture"})
        writer.add_string(PROFILE, profile)
        writer.add_array(TENSORS, names)
        writer.add_string("dflash.w1ax.config_hash", config)
        removed = _packed(dense)
        tensors = [t for t in w.tensors if t.name not in removed] + [
            t for t in q.tensors if t.name in dense
        ]
        for t in tensors:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent) as tmp:
            stream = cast(BinaryIO, tmp.file)
            writer.fout = [stream]
            writer.state = WriterState.EMPTY
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            writer.write_padding(stream, tmp.tell())
            for t in tensors:
                stream.write(t.data.data)
                writer.write_padding(stream, t.n_bytes)
            tmp.flush()
            os.fsync(tmp.fileno())
            with open_gguf(tmp.name) as dst:
                if (
                    dst.fields[PROFILE].contents() != profile
                    or dst.fields[TENSORS].contents() != names
                    or not all(_same(a, b) for a, b in zip(dst.tensors, tensors, strict=True))
                ):
                    raise ValueError("hybrid export readback mismatch")
            digest = sha256_file(Path(tmp.name))
            os.link(tmp.name, output)
    return {
        "profile": profile,
        "tensors": len(tensors),
        "bytes": output.stat().st_size,
        "sha256": digest,
    }
