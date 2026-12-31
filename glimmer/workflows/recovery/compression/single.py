import json
import struct
import sys

import torch
import torch.nn.functional as F

from artifacts.recovery.trainer.dflash2_model import greedy_walk_lattice

from .assets import OUT, D, V
from .control import sample


def single(m, tag):
    x = sample(20261231)
    anchors = x.anchors[:1]
    h = m.group_hidden(x.features, x.tokens, anchors)
    logits = m.scores(h)
    c, s, _ = m.selector_lattice(h, torch.tensor([x.tokens[anchors[0]]]))
    draft = torch.tensor(greedy_walk_lattice(c, s))
    assert torch.isfinite(h).all() and torch.isfinite(logits).all() and torch.isfinite(s).all()
    torch.save(dict(hidden=h[0], logits=logits[0], draft=draft[0]), OUT / (tag + "-single.pt"))


def metrics(a, b):
    result = {}
    for k in ("hidden", "logits"):
        result[k] = dict(
            mean_cosine=float(F.cosine_similarity(a[k], b[k]).mean()),
            relative_l2=float((a[k] - b[k]).norm() / a[k].norm()),
        )
    result["draft_matches_of_15"] = int((a["draft"] == b["draft"]).sum())
    return result


def compare(tag):
    torch.set_num_threads(3)
    ref = torch.load(OUT / (tag + "-single.pt"), weights_only=True)
    batch = torch.load(OUT / (tag + ".pt"), weights_only=True)
    rec = {"batch": metrics(ref, {k: v[0] for k, v in batch.items()})}
    for label, suffix in [("native", ""), ("native_f32_body", "-wide")]:
        record = json.loads((OUT / (tag + suffix + "-native.json")).read_text())
        data = dict(draft=torch.tensor(record["draft"]))
        with (OUT / (tag + suffix + "-output.bin")).open("rb") as f:
            assert struct.unpack("<Iiiii", f.read(20)) == (0x4F324644, 16, D, V, 1)
            for k, n in [("hidden", D), ("logits", V)]:
                data[k] = torch.frombuffer(bytearray(f.read(16 * n * 4)), dtype=torch.float32).view(
                    16, n
                )
        rec[label] = metrics(ref, data)
    print(tag, rec)
    (OUT / (tag + "-single.json")).write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        compare(name)
