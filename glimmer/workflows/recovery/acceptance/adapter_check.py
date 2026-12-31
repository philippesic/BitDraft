import torch

from assets import HERE, fixture, reviewed, validate

expected, data, _, _ = fixture()
row, actual, _, pins = reviewed(
    HERE.parent / "official-writer/synth1/raw",
    "07e745feaee5fa730912659de106e8765aaf7670265ba6a3d0de6369e90db95a",
    0,
)
ids, p = validate(row, actual)
control, q = validate(expected, data)
assert torch.equal(ids, control) and p == q and torch.equal(actual["raw"], data["raw"])
print(
    "synth1/raw",
    pins["complete"],
    "row 0 matches official6",
    len(ids),
    "IDs",
    p,
    "prompt",
    actual["raw"].numel(),
    "raw elements",
)
