import json
from pathlib import Path

root = Path(__file__).resolve().parent
batched = json.loads((root / "accept-gpu1.json").read_text())
solo = json.loads((root / "accept-b1.json").read_text())
assert solo["batch_size"] == 1
for name in ["weights", "pins", "storage", "tokens_sha256", "prompt", "stored", "gpu", "torch"]:
    assert solo[name] == batched[name]
for arm in solo["summaries"]:
    a, b = solo["traces"][arm], batched["traces"][arm]
    assert [r["gold"] for r in a] == [r["gold"] for r in b]
    proposals = sum(
        x != y
        for u, v in zip(a, b, strict=True)
        for x, y in zip(u["proposals"], v["proposals"], strict=True)
    )
    sets = sum(
        sorted(x) != sorted(y)
        for u, v in zip(a, b, strict=True)
        for x, y in zip(u["candidates"], v["candidates"], strict=True)
    )
    prefixes = sum(
        x != y
        for x, y in zip(
            solo["summaries"][arm]["committed_by_anchor"],
            batched["summaries"][arm]["committed_by_anchor"],
            strict=True,
        )
    )
    print(arm, "batch changes", proposals, "proposals", sets, "top16 sets", prefixes, "prefixes")
for r in [solo, batched]:
    print("B", r.get("batch_size", 4))
    for a, b, m, n in zip(
        r["traces"]["bf16"],
        r["traces"]["int8"],
        r["summaries"]["bf16"]["committed_by_anchor"],
        r["summaries"]["int8"]["committed_by_anchor"],
        strict=True,
    ):
        if m == n:
            continue
        j = min(m, n) - 1
        y = a["gold"][j]
        print(
            "anchor",
            a["anchor"],
            "committed",
            m,
            n,
            "first loss at",
            a["anchor"] + j + 1,
            "target",
            y,
            "proposals",
            a["proposals"][j],
            b["proposals"][j],
            "in top16",
            y in a["candidates"][j],
            y in b["candidates"][j],
        )
