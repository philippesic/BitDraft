import gc
import json
import time

import torch
from torch import nn
from torch.nn import functional as F


class Binary(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        with torch.no_grad():
            delta = w.sign().mul_(w.abs().mean(1, keepdim=True)).sub_(w)
        return F.linear(x, w + delta)


class Block(nn.Module):
    def __init__(self, width: int, binary: bool) -> None:
        super().__init__()
        layer = Binary if binary else nn.Linear
        self.up = layer(6656, width, bias=False)
        self.gate = layer(6656, width, bias=False)
        self.down = layer(width, 6656, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.layer_norm(x, (6656,))
        return x + self.down.forward(F.silu(self.gate.forward(h)) * self.up.forward(h))


def bench(width: int, binary: bool, seed: int, batch: int = 1024) -> None:
    torch.manual_seed(seed)
    with torch.device("cuda"):
        first = Block(width, binary)
        model = nn.Sequential(first, Block(width, binary))
        data = torch.randn(batch, 6656, dtype=torch.bfloat16)
        target = torch.randn_like(data)
    initial = first.up.weight[0].detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for i in range(12):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.mse_loss(model(data), target)
        loss.backward()
        opt.step()
        if i == 2:
            torch.cuda.synchronize()
            start = time.perf_counter()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000 / 9
    assert torch.isfinite(loss) and not torch.equal(initial, first.up.weight[0])
    print(
        json.dumps(
            dict(
                width=width,
                binary=binary,
                seed=seed,
                batch=batch,
                ms=ms,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                columns_s=batch * 1000 / ms,
                loss=loss.item(),
            )
        ),
        flush=True,
    )


def screen() -> None:
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    for width in (8192, 12288, 16384, 19968, 32768, 49152, 65536, 98304):
        if 6 * width * 6656 * 20 / 2**30 + 1.5 > total:
            break
        for seed in (13, 37):
            for binary in (False, True):
                try:
                    bench(width, binary, seed)
                except torch.cuda.OutOfMemoryError:
                    print("OOM", width, binary, seed, flush=True)
                    return
                gc.collect()
                torch.cuda.empty_cache()
    print("WIDTH_TRAIN_DONE")


if __name__ == "__main__":
    screen()
