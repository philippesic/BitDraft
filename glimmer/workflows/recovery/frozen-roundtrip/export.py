import numpy as np
import torch
from common import GGUF, OUT, SOURCE, SOURCE_SHA, TABLES, check, finish, identity, read
from trainer.dflash2_gguf import stream_dflash2_gguf

from bitdraft.model.export import ExportTensor
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf


def operands(model):
    tensors = {}
    clips = {}
    seen = set()

    def get(name):
        assert name not in seen
        seen.add(name)
        x = model[name]
        assert x.dtype == torch.float32 and torch.isfinite(x).all()
        return x

    tensors["enc.output_norm.weight"] = get("encoder_norm")
    tensors["output_norm.weight"] = get("output_norm")
    for i in range(5):
        block = f"blocks.{i}."
        prefix = f"blk.{i}."
        for key, name in (
            ("attn_norm", "attn_norm"),
            ("attn_q_norm", "q_norm"),
            ("attn_k_norm", "k_norm"),
            ("ffn_norm", "ffn_norm"),
        ):
            tensors[prefix + key + ".weight"] = get(block + name)
        for part in ("gate", "up", "down"):
            base = prefix + "ffn_" + part
            stem = block + part + "."
            scale = get(stem + "scale")
            assert scale.min() >= 0
            tensors[base + ".w1a1_scale"] = scale
            tensors[base + ".w1ax_midpoint"] = get(stem + "midpoint")
            gain = get(stem + "log_gain").exp()
            clip = get(stem + "log_clip").exp()
            assert (
                torch.isfinite(gain).all() and gain.min() > 0 and torch.isfinite(clip) and clip > 0
            )
            clips[base + ".w1ax.clip"] = clip.item()
            if part == "up":
                assert torch.equal(gain, tensors[prefix + "ffn_gate.w1ax_gain"])
                assert clip.item() == clips[prefix + "ffn_gate.w1ax.clip"]
            else:
                tensors[base + ".w1ax_gain"] = gain
    assert seen == model.keys() and len(seen) == 82 and len(tensors) == 62 and len(clips) == 15
    return {k: t.numpy() for k, t in tensors.items()}, clips


def main():
    ref = read("resume")
    check(SOURCE, SOURCE_SHA)
    assert ref["inputs"]["source"] == SOURCE_SHA and ref["inputs"]["target_tables"] == identity(
        TABLES
    )
    path = OUT / "step2.pt"
    ckpt = check(path, ref["checkpoint"])
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    assert state["schema"] == "dflash2-checkpoint-v1" and state["resume_inputs"] == ref["inputs"]
    assert state["recipe"] == ref["recipe"] and state["geometry"] == ref["geometry"]
    assert state["updates"] == state["optimizer_age"] == state["cursor"] == 2
    assert state["gate_up_bits"] == 8 and state["plain"] is False
    data, clips = operands(state["model"])
    extra = {
        "control.frozen": "Q4_K attention and fusion, BF16/F32 auxiliaries, packed fixed signs",
        "control.source_gguf_sha256": SOURCE_SHA,
        "control.checkpoint_sha256": ckpt,
        "control.dataset_sha256": ref["inputs"]["dataset"],
        "control.tables_sha256": identity(TABLES),
        "control.training": "synthetic-only-frozen-sign-v1",
        "dflash.w1ax.config_hash": identity(
            [ref["inputs"], ref["recipe"], ref["signs"], "frozen-sign-v1"]
        ),
    }
    assert not GGUF.exists()
    with open_gguf(SOURCE) as r:
        writer = FastGGUFWriter(None, "dflash")
        writer.copy_fields(r, skip=["general.architecture", *clips, *extra])
        for k, v in clips.items():
            writer.add_float32(k, v)
        for k, v in extra.items():
            writer.add_string(k, v)
        tensors = []
        for t in r.tensors:
            value = data.get(t.name, t.data)
            assert t.data.shape == value.shape and value.dtype == t.data.dtype
            tensors.append(ExportTensor(t.name, value, t.tensor_type, t.tensor_type.name))
        stream_dflash2_gguf(GGUF, writer, tensors)
        with open_gguf(GGUF) as out:
            assert out.fields.keys() == r.fields.keys() | extra.keys()
            assert all(out.fields[k].contents() == v for k, v in {**clips, **extra}.items())
            for k, field in r.fields.items():
                if k not in clips and k not in extra and not k.startswith("GGUF."):
                    assert bytes(field.raw_kv) == bytes(out.fields[k].raw_kv)
            changed = []
            packed = 0
            for a, b in zip(r.tensors, out.tensors, strict=True):
                assert (
                    a.name == b.name
                    and a.tensor_type == b.tensor_type
                    and np.array_equal(a.shape, b.shape)
                )
                if not np.array_equal(a.data.view(np.uint8), b.data.view(np.uint8)):
                    changed.append(a.name)
                if a.name.endswith(".w1a1_packed"):
                    packed += a.n_bytes
            assert set(changed) == set(data) and packed == 249200640
            clips_changed = sum(r.fields[k].contents() != v for k, v in clips.items())
            assert clips_changed == 15
    finish(
        gguf=check(GGUF),
        size=GGUF.stat().st_size,
        source=check(SOURCE, SOURCE_SHA),
        metadata=extra,
        checkpoint=check(path, ckpt),
        changed=changed,
        frozen=121 - len(changed),
        packed=packed,
        clips=clips,
        clips_changed=clips_changed,
    )


if __name__ == "__main__":
    main()
