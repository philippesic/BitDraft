from pilot import *
import native

k = "model.language_model.layers.0.mlp.gate_proj"
with safe_open(
    p / json.loads((p / "model.safetensors.index.json").read_text())["weight_map"][k + ".weight"],
    framework="pt",
) as f:
    layer = Packed(f.get_tensor, k)
    layer.sw = native.blocked(layer.s)
    native.test(layer, compare, ref_expand, quant)
    log("pilot complete")
