import torch
import upstream
from fixtures_width import rows, visibility
from sealed_input import require

ref, fixtures = rows()
n = 0
for key, ex, prior in fixtures:
    for a in ex.anchors:
        for w in (4, 6, 16):
            q = torch.empty(1, 32, w, 1)
            k = torch.empty(1, 8, a + w, 1)
            m = upstream._attention_mask(q, k, is_causal=False, sliding_window=2048)
            require(torch.equal(m, visibility(a, w, w, "cpu")), "mask")
            if w < 16:
                masked = visibility(a, 16, w, "cpu")
                require(
                    torch.equal(m, masked[:, :, :w, : a + w]) and not masked[..., a + w :].any(),
                    "pad",
                )
                require((visibility(a, 16, 16, "cpu") != masked).sum() == 16 * (16 - w), "count")
            n += 1
    print(
        key,
        ex.anchors,
        "slots, prefix",
        {
            d: (
                sum(min(d, len(r["gold"])) for r in prior["traces"]["bf16"]),
                sum(min(d, k) for k in prior["scores"]["bf16"]["by_anchor"]),
            )
            for d in (3, 5)
        },
    )
print("verified masks", n)
