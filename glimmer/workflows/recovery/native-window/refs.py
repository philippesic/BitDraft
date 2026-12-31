from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
import upstream
from torch.overrides import TorchFunctionMode
from trainer.dflash2_model import DFlash2Control, DFlash2Geometry, dflash2_shapes
from transformers import MuseGlimmerAssistantConfig
from transformers.cache_utils import DFlashCache
from transformers.masking_utils import create_bidirectional_sliding_window_mask


class Scores(TorchFunctionMode):
    def __init__(self):
        self.calls = []

    def __torch_function__(self, fn, types, args=(), kwargs=None):
        if fn is F.softmax:
            self.calls.append(torch.isfinite(args[0]))
        return fn(*args, **(kwargs or {}))


@torch.inference_mode()
def check(a, w, model):
    q = torch.empty(1, 32, w, 1)
    k = torch.empty(1, 8, a + w, 1)
    z = upstream._attention_mask(q, k, is_causal=False, sliding_window=2048)[0, 0]
    cfg = MuseGlimmerAssistantConfig()
    cfg._attn_implementation = "sdpa"
    cache = DFlashCache(config=cfg)
    cache.set_previous_accepted_tokens(a)
    hf = create_bidirectional_sliding_window_mask(
        config=cfg,
        inputs_embeds=torch.empty(1, w, 1),
        attention_mask=None,
        cache=cache,
        allow_is_bidirectional_skip=False,
    )[0, 0]
    pos = torch.arange(a + w)
    distance = pos[a:, None] - pos[None, :]
    assert torch.equal(z, distance.abs() < 2048)
    assert torch.equal(hf, distance.abs() <= 2048)
    g = DFlash2Geometry.tiny_synthetic(layers=5, slots=16, window=2048)
    v = 32
    tensors = {name: torch.randn(shape) * 0.02 for name, shape in dflash2_shapes(g, v).items()}
    vocab = torch.randn(v, g.hidden)
    net = DFlash2Control(tensors, vocab, vocab, mask=31, geometry=g, plain=True, gate_up_bits=4)
    with Scores() as s:
        y = net.group_hidden(torch.randn(a + w, g.taps * g.hidden), (7,) * (a + w), (a,), slots=w)
    assert torch.isfinite(y).all() and len(s.calls) == 5
    for m in s.calls:
        assert m.shape[-2:] == (w, 2047 + w)
        assert torch.equal(F.pad(m, (a - 2047, 0)), z.expand(*m.shape[:-2], w, a + w))
    print(
        "references",
        transformers.__version__,
        a,
        w,
        "trainer",
        len(s.calls),
        "Z vs HF",
        int((z != hf).sum()),
    )
    data = Path(f"{model}-mask-{a}-{w}.txt")
    assert data.exists()
    rows = [list(map(int, line.split())) for line in data.read_text().splitlines()]
    assert len(rows) == 5 * w
    for ix, (l, j, first, end, total) in enumerate(rows):
        assert (l, j) == divmod(ix, w)
        native = (pos >= first) & (pos < end)
        assert int(native.sum()) == total and torch.equal(native, z[j])
        assert torch.where(native != hf[j])[0].tolist() == [a + j - 2048]
    print(model, "native vs trainer/Z", 0, "native vs HF", 5 * w)


torch.manual_seed(42)
for anchor in (2060, 4080):
    for width in (4, 16):
        check(anchor, width, "q4")
        if anchor == 2060:
            check(anchor, width, "w1")
