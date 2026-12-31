import math

import numpy as np
import torch
from common import GGUF, OUT, check, finish, read
from metrics import compare


@torch.no_grad()
def reload_export(load, inference, signatures):
    ref = read("resume")
    exported = read("export")
    assert ref["checkpoint"] == exported["checkpoint"]
    check(OUT / "step2.pt", ref["checkpoint"])
    state = torch.load(OUT / "step2.pt", map_location="cpu", weights_only=True, mmap=True)
    model = load(GGUF, exported["gguf"])
    assert model.baseline_sha256 == ref["inputs"]["baseline"]
    assert signatures(model) == ref["signs"]
    assert model.target_tables_sha256 == ref["inputs"]["target_tables"]
    params = dict(model.named_parameters(remove_duplicate=False))
    assert state["model"].keys() == params.keys() and len(params) == 82
    drift = {}
    for name, p in params.items():
        x = state["model"][name]
        if name.endswith("log_gain"):
            expected = x.exp().log()
        elif name.endswith("log_clip"):
            expected = torch.full_like(x, math.log(float(x.exp())))
        else:
            expected = x
        assert torch.equal(p, expected), name
        if name.endswith(("log_gain", "log_clip")):
            drift[name] = dict(
                log_max_abs=float((x - p).abs().max()),
                value_max_abs=float((x.exp() - p.exp()).abs().max()),
            )
    assert len(drift) == 30 and len({id(params[k]) for k in drift}) == 20
    check(OUT / "before.npz", ref["inference"]["sha256"])
    probe = inference(model, OUT / "after.npz")
    with np.load(OUT / "before.npz") as before, np.load(OUT / "after.npz") as after:
        metrics = compare(after, before)
        exact = {name: bool(np.array_equal(before[name], after[name])) for name in before.files}
    print("round-trip comparison", metrics, exact)
    finish(
        gguf=check(GGUF, exported["gguf"]),
        signs=signatures(model),
        baseline=model.baseline_sha256,
        readback=len(params),
        unique=len(list(model.parameters())),
        drift=drift,
        inference=probe,
        comparison=metrics,
        all_slots_exact=exact,
    )
