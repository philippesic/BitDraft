import json
from pathlib import Path

import torch

from artifacts.recovery.trainer.dflash2_model import DFlash2Geometry, dflash2_shapes
from bitdraft.io import sha256_file

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / "glimmer-production"
ASSIST = ROOT / "Muse-Glimmer-1.5-30B-assistant"
TARGET = ROOT / "Muse-Glimmer-1.5-30B-NVFP4"
RAW = ASSIST / "model.safetensors"
SHARD = TARGET / "model-00001-of-00005.safetensors"
V, D, MASK = 202048, 6656, 201818
SHA = "8efd4ed1bdafd9f0b606a58a5c6d7fe36ae56cc0b64989140a0c5f1a8cbeecfa"
TARGET_SHA = "577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc"
TABLES = ["model.language_model.embed_tokens", "lm_head"]


def config():
    c = json.loads((ASSIST / "config.json").read_text())
    d = c["dflash_config"]
    assert c["vocab_size"] == V and d["mask_token_id"] == MASK
    g = DFlash2Geometry(
        hidden=c["hidden_size"],
        intermediate=c["intermediate_size"],
        heads=c["num_attention_heads"],
        kv_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        layers=c["num_hidden_layers"],
        slots=d["block_size"],
        window=c["sliding_window"],
        target_layers=tuple(i + 1 for i in d["target_layer_ids"]),
        swa_pattern=tuple(x == "sliding_attention" for x in c["layer_types"]),
        epsilon=c["rms_norm_eps"],
        theta=c["rope_parameters"]["rope_theta"],
        conv_kernel_size=d["conv_kernel_size"],
        conv_group_size=d["conv_group_size"],
        selector_rank=d["selector_rank"],
        selector_top_k=d["selector_top_k"],
        logit_scale=d.get("output_multiplier", c.get("output_multiplier", 0.0)),
        final_logit_softcapping=d.get("final_logit_softcapping", c.get("final_logit_softcapping", 0.0)),
        tie_word_embeddings=c["tie_word_embeddings"],
    )
    assert g == DFlash2Geometry(conv_group_size=16)
    return g


def read(path, wanted=None):
    with path.open("rb") as stream:
        n = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(n))
    buf = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)
    for k, v in header.items():
        if k == "__metadata__" or (wanted is not None and k not in wanted):
            continue
        a, b = v["data_offsets"]
        dt = {
            "BF16": torch.bfloat16,
            "U8": torch.uint8,
            "F8_E4M3": torch.float8_e4m3fn,
            "F32": torch.float32,
        }[v["dtype"]]
        yield k, buf[n + 8 + a : n + 8 + b].view(dt).view(v["shape"])


def rename(k):
    if not k.startswith("layers."):
        return {
            "hidden_norm.weight": "enc.output_norm.weight",
            "norm.weight": "output_norm.weight",
            "fc.weight": "fc.weight",
            "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
            "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
            "candidate_selector.successor_codebook": "selector_successor.weight",
        }[k]
    _, i, s = k.split(".", 2)
    return f"blk.{i}." + (
        s.replace("post_attention_layernorm", "ffn_norm")
        .replace("input_layernorm", "attn_norm")
        .replace("self_attn.o_proj", "attn_output")
        .replace("self_attn.", "attn_")
        .replace("attention_conv.", "attn_conv_")
        .replace("mlp_conv.", "ffn_conv_")
        .replace("base_kernel", "base")
        .replace("kernel_projection", "PROJ")
        .replace("mlp.", "ffn_")
        .replace("_proj.", ".")
        .replace("PROJ", "proj")
    )


def source():
    shapes = dflash2_shapes(config(), V)
    tensors = {}
    for k, x in read(RAW):
        name = rename(k)
        assert name not in tensors and x.shape == shapes[name] and x.dtype == torch.bfloat16, k
        assert all(torch.isfinite(p).all() for p in x.split(512)), k
        tensors[name] = x
    assert tensors.keys() == shapes.keys() and len(tensors) == 81
    return tensors


def tables():
    receipt = json.loads((OUT / "assets.json").read_text())
    result = []
    for name in TABLES:
        path = OUT / (name + ".bf16")
        assert path.stat().st_size == V * D * 2 and sha256_file(path) == receipt[name]["sha256"]
        result.append(torch.from_file(str(path), size=V * D, dtype=torch.bfloat16).reshape(V, D))
    return tuple(result)


def prepare():
    torch.set_num_threads(4)
    assert sha256_file(RAW) == SHA and sha256_file(SHARD) == TARGET_SHA
    data = source()
    rec = dict(
        assistant_sha256=SHA,
        target_shard_sha256=TARGET_SHA,
        source_bytes=RAW.stat().st_size,
        geometry=config().to_dict(),
        weights=sum(t.numel() for t in data.values()),
        shapes={k: list(t.shape) for k, t in data.items()},
    )
    print("finite BF16 tensors", len(data), rec["weights"], flush=True)
    del data
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    for name in TABLES:
        base = name + ".weight"
        a = dict(read(SHARD, {base, base + "_scale", base + "_scale_2"}))
        w, s, g = a[base], a[base + "_scale"], a[base + "_scale_2"].item()
        assert w.shape == (V, D // 2) and s.shape == (V, D // 16) and g > 0
        path = OUT / (name + ".bf16")
        tmp = path.with_suffix(".part")
        peak = 0
        with tmp.open("wb") as stream:
            for p, q in zip(w.split(512), s.split(512), strict=True):
                codes = torch.stack([p & 15, p >> 4], -1).reshape(len(p), -1, 16)
                x = (lut[codes.long()] * q.float().unsqueeze(-1) * g).bfloat16()
                assert torch.isfinite(x).all() and q.float().min() >= 0
                peak = max(peak, x.abs().max().item())
                x.view(torch.uint16).numpy().tofile(stream)
        assert tmp.stat().st_size == V * D * 2 and peak > 0
        tmp.replace(path)
        rec[name] = dict(scale=g, peak=peak, bytes=path.stat().st_size, sha256=sha256_file(path))
        print(name, rec[name], flush=True)
    (OUT / "assets.json").write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
