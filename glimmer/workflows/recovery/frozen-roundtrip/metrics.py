import numpy as np


def compare(actual, reference):
    metrics = {}
    for field in ("hidden", "logits"):
        x = actual[field][1:].astype(np.float64)
        y = reference[field][1:].astype(np.float64)
        assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        metrics[field] = dict(
            exact=bool(np.array_equal(x, y)),
            max_abs=float(np.max(np.abs(x - y))),
            relative_l2=float(np.linalg.norm(x - y) / np.linalg.norm(y)),
            mean_cosine=float(((x * y).sum(1) / denom).mean()),
        )
    a, b = actual["candidates"][1:], reference["candidates"][1:]
    assert a.shape == b.shape == (15, 16)
    metrics["shared_of_240"] = sum(len(set(x) & set(y)) for x, y in zip(a, b, strict=True))
    metrics["unary_of_15"] = int(
        np.sum(actual["logits"][1:].argmax(1) == reference["logits"][1:].argmax(1))
    )
    metrics["draft_of_15"] = int(np.sum(np.array(actual["draft"]) == np.array(reference["draft"])))
    return metrics
