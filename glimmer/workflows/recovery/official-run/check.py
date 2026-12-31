from pilot import *
from collections import Counter
from hashlib import sha256


def validate():
    quantization = json.loads((p / "hf_quant_config.json").read_text())["quantization"]
    assert quantization["kv_cache_quant_algo"] is None
    idx = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    files = {f.name: safe_open(f, framework="pt") for f in p.glob("*.safetensors")}
    hist = Counter()
    for key in idx:
        if not (
            key.startswith("model.language_model.") or key.startswith("lm_head.")
        ) or not key.endswith(".weight"):
            continue
        mod = key[:-7]

        def get(suffix):
            k = mod + "." + suffix
            return files[idx[k]].get_tensor(k)

        if "norm" in mod:
            assert get("weight").dtype == bf
            hist["norm"] += 1
            continue
        algo = "NVFP4" if ".mlp." in mod else "W4A16_NVFP4"
        assert quantization["quantized_layers"][mod] == dict(quant_algo=algo, group_size=16)
        assert (mod + ".input_scale" in idx) == (algo == "NVFP4")
        if algo == "NVFP4":
            assert get("input_scale").item() > 0
        w, s, g = get("weight"), get("weight_scale"), get("weight_scale_2")
        assert (
            w.dtype == t.uint8
            and s.dtype == t.float8_e4m3fn
            and g.dtype == t.float32
            and g.item() > 0
        )
        assert w.shape == (s.shape[0], s.shape[1] * 8)
        assert t.isfinite(ref_expand(w[:1], s[:1], g)).all()
        hist[algo] += 1
    print(hist)
    assert hist == dict(norm=209, NVFP4=156, W4A16_NVFP4=262)
    values = t.tensor(
        [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 6.0]
    )
    expected = t.tensor(
        [0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 6.0, 6.0]
    )
    for sign in [-1, 1]:
        assert t.equal(quant(values * sign, t.tensor(1.0)), expected * sign)
    print("RTNE passed")
    prepare()
    for line in (p.parent / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if name.startswith(p.name + "/") or name.startswith(a.name + "/"):
            with (p.parent / name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest
            print("verified", name, flush=True)


if __name__ == "__main__":
    validate()
