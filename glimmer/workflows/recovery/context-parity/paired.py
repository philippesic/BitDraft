import struct

import numpy as np
import torch
from torch.nn import functional as F
from trainer.dflash2_model import greedy_walk_lattice

from bitdraft.train.trainer import label_weights

D, V = 6656, 202048


def read_native(path):
    with path.open("rb") as f:
        assert struct.unpack("<Iiiii", f.read(20)) == (0x4F324644, 16, D, V, 1)
        h, l, s = [
            torch.from_numpy(np.fromfile(f, "<f4", 16 * w).reshape(16, w)) for w in (D, V, D)
        ]
        assert not f.read(1)
    assert torch.equal(s[:, :16], s[:, :16].long().float())
    return h, l, s[:, :16].long(), s[:, 16:272].reshape(16, 16, 16)


def inspect(h, l, c, s, y):
    assert all(torch.isfinite(x).all() for x in (h, l, s))
    assert c[1:].min() >= 0 and c[1:].max() < V
    assert all(len(set(row)) == 16 for row in c[1:].tolist())
    draft = greedy_walk_lattice(c[None], s[None])[0]
    unary = l[1:].argmax(dim=-1)
    values = l[1:].topk(17, dim=1).values
    actual = l[1:].gather(1, c[1:]).sort(dim=1, descending=True).values
    assert torch.equal(actual, values[:, :16])
    m = len(y)
    ce = F.cross_entropy(l[1 : m + 1], y, reduction="none")
    covered = (c[1 : m + 1] == y[:, None]).any(dim=1)
    assert all(
        not (d == label and not ok)
        for d, label, ok in zip(draft[:m], y.tolist(), covered.tolist(), strict=True)
    )
    return dict(
        unary=unary.tolist(),
        selector=draft,
        covered=covered.tolist(),
        ce=ce.tolist(),
        loss=float((ce * label_weights(m)).sum()),
        tie1=(values[:, 0] == values[:, 1]).tolist(),
        tie16=(values[:, 15] == values[:, 16]).tolist(),
        margin=(values[:, 0] - values[:, 1]).tolist(),
    )


def evaluate(model, t, a, info, path):
    ids = tuple(t["tokens"].tolist())
    features = torch.zeros_like(t["raw"])
    features[:a].copy_(t["raw"][:a])
    h = model.group_hidden(features, ids, (a,))
    del features
    c, s, _ = model.selector_lattice(h, torch.tensor([ids[a]]))
    y = torch.tensor(info["labels"])
    m = len(y)
    logits = model.scores(h[0, 1 : 1 + m])
    assert model.chunks[-2:] == [[1, 16, V], [m, V]]
    full = F.linear(h[0].bfloat16(), model.lm_head).float()
    same = torch.equal(full[1 : m + 1], logits)
    pt = (h[0], full, c[0], s[0])
    nt = read_native(path)
    p = inspect(*pt, y)
    n = inspect(*nt, y)
    if not same:
        ce = F.cross_entropy(logits, y, reduction="none")
        p["loss"] = float((ce * label_weights(m)).sum())
        p["ce"] = ce.tolist()

    def cos(idx):
        return F.cosine_similarity(pt[idx][1:], nt[idx][1:], dim=1).tolist()

    overlap = [
        len(set(u) & set(v)) for u, v in zip(pt[2][1:].tolist(), nt[2][1:].tolist(), strict=True)
    ]
    return dict(
        python=p, native=n, hidden_cos=cos(0), logit_cos=cos(1), shared=overlap, head_match=same
    )
