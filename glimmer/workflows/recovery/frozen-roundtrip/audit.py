from hashlib import sha256

import numpy as np
import torch
from common import GGUF, OUT, SOURCE, SOURCE_SHA, TABLES, R, check, finish, identity, read

from bitdraft.model.gguf_io import open_gguf


def digest(t):
    return sha256(t.reshape(-1).view(torch.uint8).numpy()).hexdigest()


def checkpoint(step, receipt, expected):
    path = OUT / f"step{step}.pt"
    pin = check(path, receipt["checkpoint"])
    state = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    assert state["schema"] == "dflash2-checkpoint-v1"
    assert state["device"] == "cpu" and state["resume_inputs"] == receipt["inputs"]
    assert state["geometry"] == receipt["geometry"] and state["recipe"] == receipt["recipe"]
    assert state["updates"] == state["cursor"] == state["optimizer_age"] == step
    assert state["last_loss"] == expected["loss"] and state["gradient_norm"] == expected["norm"]
    assert state["clocks"]["observed_labels"] == state["clocks"]["dataset_labels"] == step * 15
    assert digest(state["rng"]) == expected["rng"]
    assert state["cuda_rng"] is None
    unique = {}
    for name, tensor in state["model"].items():
        if name.endswith((".up.log_clip", ".up.log_gain")):
            assert torch.equal(tensor, state["model"][name.replace(".up.", ".gate.")])
        else:
            unique[name] = tensor
    assert len(unique) == 72 and len(state["model"]) == 82
    assert identity({k: digest(v) for k, v in unique.items()}) == expected["parameters"]
    optimizer = state["optimizer"]
    assert identity(optimizer["param_groups"]) == expected["groups"]
    assert set(optimizer["state"]) == set(range(72))
    moments = {}
    for group in optimizer["param_groups"]:
        label = group["name"]
        assert group["fused"] and group["lr"] == 1e-5 and group["weight_decay"] == 0
        suffix = {"gain": "log_gain", "clip": "log_clip"}.get(label, label)
        names = [k for k in unique if k.endswith(suffix)]
        for name, index in zip(names, group["params"], strict=True):
            values = optimizer["state"][index]
            assert values["step"].item() == step
            for key in ("exp_avg", "exp_avg_sq"):
                assert values[key].shape == unique[name].shape
                assert values[key].count_nonzero() and torch.isfinite(values[key]).all()
            moments[name] = {k: digest(v) for k, v in values.items()}
    assert moments.keys() == unique.keys() and identity(moments) == expected["adam"]
    return dict(sha256=pin, bytes=path.stat().st_size, adam=len(moments), params=len(unique))


def main():
    ref, res, exp, reload, native, parity = [
        read(k) for k in ("reference", "resume", "export", "reload", "native", "parity")
    ]
    assert ref["process"] != res["process"] and ref["next"] == res["next"]
    assert ref["checkpoint"] == res["parent"] and exp["checkpoint"] == res["checkpoint"]
    assert ref["inputs"] == res["inputs"] and ref["recipe"] == res["recipe"]
    assert ref["inputs"]["source"] == check(SOURCE, SOURCE_SHA)
    assert ref["inputs"]["baseline"] == reload["baseline"]
    for key, pin in TABLES.items():
        check(R / "compression" / (key + ".bf16"), pin)
    assert ref["inputs"]["target_tables"] == identity(TABLES)
    assert (
        ref["signs"] == ref["signs_after"] == res["signs"] == res["signs_after"] == reload["signs"]
    )
    assert len(res["signs"]) == 15 and len(res["rejected"]) == 3
    assert res["groups"] == ref["groups"]
    groups = res["groups"].values()
    assert all(
        g["changed_tensors"] == g["nonzero_grads"] == g["nonzero_moments"] == g["tensors"]
        for g in groups
    )
    first = checkpoint(1, ref, ref["first"]["state"])
    second = checkpoint(2, res, res["next"]["state"])
    assert check(GGUF, exp["gguf"]) == reload["gguf"] == parity["gguf"] == native["gguf"]
    assert exp["frozen"] == 59 and len(exp["changed"]) == 62 and exp["clips_changed"] == 15
    assert reload["unique"] == 72 and all(reload["all_slots_exact"].values())
    check(OUT / "before.npz", res["inference"]["sha256"])
    check(OUT / "after.npz", reload["inference"]["sha256"])
    with np.load(OUT / "before.npz") as before, np.load(OUT / "after.npz") as after:
        assert all(np.array_equal(before[k], after[k]) for k in before.files)
    check(OUT / "native.bin", native["output"])
    for key in ("source", "updated"):
        p = parity[key]
        assert p["hidden"]["mismatches"] == p["logits"]["mismatches"] == 0
        assert (
            p["candidate_mismatches"] == p["transition_mismatches"] == 0
            and p["draft_matches"] == 15
        )
    assert parity["updated"]["draft"] == native["draft"]
    assert (OUT / "parity.log").read_text().count("with q4_K_8x8") == 62
    with open_gguf(GGUF) as r:
        assert r.fields["control.checkpoint_sha256"].contents() == second["sha256"]
        assert r.fields["control.source_gguf_sha256"].contents() == SOURCE_SHA
        assert len(r.tensors) == 121
    finish(
        first=first,
        second=second,
        gguf=exp["gguf"],
        scalar_changes=sum(g["changed"] for g in groups),
        max_log_drift=max(v["log_max_abs"] for v in reload["drift"].values()),
        max_value_drift=max(v["value_max_abs"] for v in reload["drift"].values()),
        rss_peak_kib=max(r["rss_kib"] for r in (ref, res, exp, reload, native, parity)),
    )


if __name__ == "__main__":
    main()
