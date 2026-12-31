import hashlib
import json
import signal
import time
from pathlib import Path

import torch as t
from safetensors import safe_open
from torch import nn

from bitdraft.data.protection import canonical_identity

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "glimmer-production"
TARGET = BASE / "Muse-Glimmer-1.5-30B-NVFP4"
DRAFT = BASE / (TARGET.name + "-assistant")
FIXTURE = HERE.parent / "official-run/official6"
TARGET_ID = "c89f471349b198c07e0f36ea39ec126a2cd3b3a19fb59cdb9ad1d9e45229269d"
TAPS = [1, 13, 25, 37, 49]
BF = t.bfloat16
START = time.monotonic()
PINS = {
    "features.pt": "911d3113e64a0f152bdc8849416b4c769881304dec32f57a320c9342cccf315a",
    "fused.bin": "e47b08739080e7fb0fd65ae6391d5f4ab4ebe0e985d855bd5f44aa576fa57b92",
    "synthetic.jsonl": "8d31c6d6fe420e6efef6043222dc9b5504926ceb2155140591f1d7246c69dfed",
    "writer/shards/streams-00000.json": "cf4092105e5d1ed3024e83c38f8176a277536814123ff0eeb86c583b2ac1a514",
}


def log(*items):
    signal.alarm(120)
    print(f"{time.monotonic() - START:.2f}s", *items, flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    require(digest(path) == expected, f"SHA-256 mismatch: {path}")
    return path


def packages():
    sums = verify(
        BASE / "SHA256SUMS", "508103cedf4a7f68884115d3908a276dcc905ca9de200b347efb7e4146fae2c9"
    )
    lines = sums.read_text().splitlines()
    require(
        canonical_identity([s for s in lines if TARGET.name + "/" in s]) == TARGET_ID,
        "target identity",
    )
    pins = {p: sha for sha, p in map(str.split, lines)}
    used = {}
    for path in (
        TARGET / "config.json",
        TARGET / "model.safetensors.index.json",
        TARGET / "model-00001-of-00005.safetensors",
        DRAFT / "config.json",
        DRAFT / "model.safetensors",
    ):
        key = str(path.relative_to(BASE))
        verify(path, pins[key])
        used[key] = pins[key]
    log("verified", len(used), "official files")
    return used


def validate(row, data):
    s = row["stream"]
    tokens = s["tokens"]
    prompt = s["prompt_tokens"]
    n = len(tokens)
    require(s["schema"] == "token-stream-v1" and s["target_sha256"] == TARGET_ID, "stream identity")
    require(
        s["origin"]["target_precision"].upper() == "NVFP4"
        and s["origin"]["temperature"] == 0
        and not s["origin"]["truncated"],
        "greedy NVFP4 required",
    )
    require(
        0 < prompt < n - 1 and n <= 2048 and s["supervised_spans"] == [[prompt - 1, n - 1]], "span"
    )
    require(
        tokens == list(data["stream"])
        and tokens[0] == 200000
        and all(type(x) is int and 0 <= x < 202048 for x in tokens),
        "stream drift",
    )
    require({200001, 200008, 201818}.isdisjoint(tokens[prompt:]), "unexpected stop or mask")
    require(
        canonical_identity({"tokens": tokens}) == s["tokens_sha256"]
        and canonical_identity({"tokens": tokens[:prompt]}) == row["source_row"]["token_sha256"],
        "token hashes",
    )
    for name, width in (("raw", 33280), ("fused", 6656)):
        if name == "fused" and name not in data:
            continue
        x = data[name]
        require(x.dtype == BF and x.shape == (n, width) and t.isfinite(x).all(), name)
    return t.tensor(tokens), prompt


def fixture():
    files = {k: verify(FIXTURE / k, v) for k, v in PINS.items()}
    row = json.loads(files["synthetic.jsonl"].read_text())
    sealed = json.loads(files["writer/shards/streams-00000.json"].read_text())["records"][0][
        "stream"
    ]
    sealed["origin"]["target_precision"] = sealed["origin"]["target_precision"].upper()
    require(sealed == row["stream"] and row["source"] == "synthetic", "sealed writer mismatch")
    data = t.load(files["features.pt"], weights_only=True, map_location="cpu")
    return row, data, files["fused.bin"].read_bytes(), PINS


def unpack(f, name, rows=None):
    w, s, g = [
        f.get_tensor(name + "." + suffix) for suffix in ("weight", "weight_scale", "weight_scale_2")
    ]
    require(
        w.dtype == t.uint8
        and s.dtype == t.float8_e4m3fn
        and g.dtype == t.float32
        and t.isfinite(g)
        and g > 0
        and w.shape == (len(s), s.shape[1] * 8),
        name,
    )
    if rows is not None:
        w, s = w[rows], s.view(t.uint8)[rows].view(t.float8_e4m3fn)
    code = t.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    byte = t.arange(256)
    pairs = code[t.stack((byte % 16, byte // 16), 1)]
    scales = byte.byte().view(t.float8_e4m3fn).float()
    lookup = (pairs[None] * scales[:, None, None] * g).to(BF).view(t.int32).flatten()
    y = t.empty((len(w), w.shape[1] * 2), dtype=BF)
    for i in range(0, len(w), 512):
        block = slice(i, i + 512)
        idx = s[block].view(t.uint8).int().unsqueeze(-1) * 256 + w[block].view(len(w[block]), -1, 8)
        y[block].view(t.int32).copy_(t.index_select(lookup, 0, idx.flatten()).view_as(w[block]))
    sample = [0, len(w) // 2, -1]
    bits = t.stack((w[sample] & 15, w[sample] >> 4), -1).long().view(3, -1, 16)
    expected = (
        code[bits] * s.view(t.uint8)[sample].view(t.float8_e4m3fn).float()[..., None] * g
    ).to(BF)
    require(
        t.equal(y[sample], expected.flatten(1)) and t.isfinite(s.float()).all(), "unpack " + name
    )
    return y


class ChunkedHead(nn.Linear):
    def forward(self, hidden):
        return t.cat([nn.functional.linear(hidden, w) for w in self.weight.split(8192)], -1)


def load(tokens):
    verify(HERE / "upstream.py", "a001a79f20a93bd911d79dacccb747e39971409926986e0372b54b3fab5e5bfd")
    import upstream

    cfg = json.loads((DRAFT / "config.json").read_text())
    require(cfg.pop("quantization_config")["quant_algo"] == "W4A16_NVFP4", "wrong weights")
    c = upstream.Qwen3Config(**cfg)
    with t.device("meta"):
        model = upstream.DFlash2DraftModel(c)
    require(
        model.target_layer_ids == TAPS
        and model.mask_token_id == 201818
        and model.block_size == 16
        and model.hidden_norm.variance_epsilon == 1e-5
        and c.is_causal is False
        and c.sliding_window == 2048
        and model.candidate_selector.top_k == 16
        and model.candidate_selector.hidden_projection.out_features == 256,
        "geometry",
    )
    state = {}
    with safe_open(DRAFT / "model.safetensors", framework="pt") as f:
        keys = set(f.keys())
        consumed = set()
        for name, p in model.named_parameters():
            k = name.removesuffix(".weight") if "_codebook." in name else name
            if k + "_scale" in keys:
                v = unpack(f, k.removesuffix(".weight"))
                consumed.update([k + "_scale", k + "_scale_2"])
            else:
                v = f.get_tensor(k)
            consumed.add(k)
            require(v.shape == p.shape and v.dtype == BF, k)
            state[name] = v.cuda()
            if k.endswith("mlp.down_proj.weight"):
                log("expanded", k)
        require(consumed == keys and len(keys) == 153 and len(state) == 81, "missing weights")
    model.load_state_dict(state, strict=True, assign=True)
    model.rotary_emb = upstream.Qwen3RotaryEmbedding(c).cuda()
    model.eval().requires_grad_(False)
    require(all(p.dtype == BF and p.device.type == "cuda" for p in model.parameters()), "dtype")
    log("strict load", len(state), "parameters")
    shard = "model-00001-of-00005.safetensors"
    index = json.loads((TARGET / "model.safetensors.index.json").read_text())["weight_map"]
    emb = "model.language_model.embed_tokens"
    require(
        all(
            index[k + "." + suffix] == shard
            for k in (emb, "lm_head")
            for suffix in ("weight", "weight_scale", "weight_scale_2")
        ),
        "target shard",
    )
    with safe_open(TARGET / shard, framework="pt") as f:
        ids, inv = t.cat([tokens, t.tensor([model.mask_token_id])]).unique(return_inverse=True)
        embedding = unpack(f, emb, ids)[inv]
        head = ChunkedHead(c.hidden_size, c.vocab_size, bias=False, device="meta")
        head.weight = nn.Parameter(unpack(f, "lm_head").cuda(), requires_grad=False)
    require(head.weight.shape == (202048, 6656), "head")
    log("target head and", len(ids), "unique embedding rows ready")
    return model, embedding.cuda(), head


def reviewed(folder, complete_sha, index):
    from safetensors.torch import load_file

    from bitdraft.io import file_ref

    complete = json.loads(verify(folder / "complete.json", complete_sha).read_text())
    spec = json.loads((folder / "specification.json").read_text())
    settings = spec["settings"]
    require(
        spec["schema"] == "glimmer-official-direct-v1"
        and spec["target"] == TARGET_ID
        and canonical_identity(spec) == complete["run_sha256"]
        and settings["features"] == "raw"
        and settings["hf_outputs"] == TAPS
        and settings["encoder_norm_eps"] == 1e-5
        and settings["batch"] == 1
        and settings["mlp"] == "native.scaled_mm.NVFP4"
        and settings["schedule"] == "fresh-cache full-prompt then one stored answer token per call",
        "pinned raw direct capture required",
    )
    d = folder / "rows" / f"{index:05d}"
    selected = [r for r in complete["rows"] if r["index"] == index]
    require(len(selected) == 1 and d.is_dir() and not d.is_symlink(), "row missing")
    files = [file_ref(d / k, d) for k in ("record.json", "capture.safetensors")]
    require(
        selected[0]["files"] == files == json.loads((d / "receipt.json").read_text()),
        "row digest mismatch",
    )
    meta = json.loads((d / "record.json").read_text())
    tensors = load_file(d / "capture.safetensors", device="cpu")
    row = meta["stream_row"]
    raw = tensors["raw"]
    tokens = row["stream"]["tokens"]
    p = row["stream"]["prompt_tokens"]
    end = meta["terminal_id"]
    require(
        meta["index"] == index
        and meta["run_sha256"] == complete["run_sha256"]
        and end in (None, 200001, 200008)
        and meta["generated"] == tokens[p:] + ([] if end is None else [end])
        and meta["counts"]
        == dict(
            embedding_rows=len(tokens),
            lm_head=len(meta["generated"]),
            fc=0,
            a4=156 * (1 + len(tokens) - p),
        )
        and hashlib.sha256(raw.contiguous().view(t.uint8).numpy()).hexdigest() == meta["raw_sha256"]
        and tensors["tokens"].dtype == t.int64,
        "raw direct capture witness mismatch",
    )
    return (
        row,
        dict(raw=raw, stream=tensors["tokens"].tolist()),
        None,
        dict(complete=complete_sha, index=index, files=files),
    )
