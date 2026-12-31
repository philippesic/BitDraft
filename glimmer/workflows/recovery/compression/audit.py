import json
from collections import Counter

import numpy as np
import torch

from artifacts.recovery.trainer.dflash2_model import is_dflash2_ffn
from bitdraft.io import sha256_file
from bitdraft.model.gguf_io import open_gguf

from .assets import OUT, RAW, SHA, source
from .single import compare


def audit():
    torch.set_num_threads(3)
    assert sha256_file(RAW) == SHA
    src = source()
    summary = {}
    for bits in (4, 8):
        tag = f"w1a{bits}"
        compare(tag)
        path = OUT / (tag + "-native.gguf")
        stats = Counter()
        checked = 0
        with open_gguf(path) as reader:
            tensors = {t.name: t for t in reader.tensors}
            assert len(tensors) == len(reader.tensors) == 121
            for name, x in src.items():
                if is_dflash2_ffn(name):
                    base = name.removesuffix(".weight")
                    item = tensors[base + ".w1a1_packed"]
                    assert item.tensor_type.name == "I32"
                    codes = item.data.view(np.uint8).reshape(len(x), -1)
                    for i in range(0, len(x), 256):
                        signs = np.packbits(
                            (x[i : i + 256] >= 0).numpy(), axis=1, bitorder="little"
                        )
                        assert np.array_equal(signs, codes[i : i + 256])
                    checked += x.numel()
                    expected = 8 if "down" in name else bits
                    assert int(reader.fields[base + ".w1ax.bits"].contents()) == expected
                else:
                    item = tensors[name]
                    assert tuple(reversed(item.shape.tolist())) == tuple(x.shape)
                    if "norm" in name or name.endswith("_conv_base"):
                        assert item.tensor_type.name == "F32" and np.array_equal(
                            item.data, x.float().numpy()
                        )
                    else:
                        assert item.tensor_type.name == "BF16" and np.array_equal(
                            item.data, x.view(torch.uint8).numpy()
                        )
            for name, t in tensors.items():
                group = (
                    "signs"
                    if "packed" in name
                    else "affine"
                    if ".w1" in name
                    else "norms"
                    if "norm" in name
                    else "conv"
                    if "conv" in name
                    else "selector"
                    if "selector" in name
                    else "fusion"
                    if name == "fc.weight"
                    else "attention"
                )
                stats[group] += t.n_bytes
            stats["header_and_padding"] = path.stat().st_size - sum(stats.values())
        assert checked == 15 * 6656 * 19968
        digest = sha256_file(path)
        assert digest == json.loads((OUT / (tag + "-native.json")).read_text())["sha256"]
        summary[tag] = dict(
            bytes=dict(stats),
            checked_signs=checked,
            sha256=digest,
            file_bytes=path.stat().st_size,
            source_ratio=RAW.stat().st_size / path.stat().st_size,
        )
    print(json.dumps(summary, indent=2))
    (OUT / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    audit()
