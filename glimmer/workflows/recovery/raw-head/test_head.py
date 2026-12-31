import json
import tempfile
from dataclasses import replace
from pathlib import Path

import torch

from artifacts.recovery.compression.assets import ASSIST, ROOT, TARGET, config
from artifacts.recovery.trainer.dflash2_gguf import _geometry_from_reader, load_dflash2_control
from artifacts.recovery.trainer.dflash2_model import DFlash2Geometry, greedy_walk_lattice
from artifacts.recovery.trainer.synthetic_fixtures import make_tiny_dflash2_inputs
from bitdraft.model.gguf_io import open_gguf

assert __debug__
for folder in (ASSIST, ROOT / (TARGET.name + "-assistant")):
    c = json.loads((folder / "config.json").read_bytes())
    for k in ("output_multiplier", "final_logit_softcapping"):
        assert k not in c and k not in c["dflash_config"]
target = json.loads((TARGET / "config.json").read_bytes())["text_config"]
assert target["final_logit_softcapping"] == 20 and 0.196 < target["output_multiplier"] < 0.197
with open_gguf(next((ROOT.parent / "glimmer-pilot").glob("dflash-*.gguf"))) as file:
    assert not {"dflash.logit_scale", "dflash.final_logit_softcapping"} & file.fields.keys()
    ref, mask = _geometry_from_reader(file)
    assert mask == 201818
official = DFlash2Geometry.glimmer_official()
assert config() == official
assert (
    official.logit_scale == ref.logit_scale == 0
    and official.final_logit_softcapping == ref.final_logit_softcapping == 0
)
with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
    cfg = replace(
        DFlash2Geometry.tiny_synthetic(),
        logit_scale=official.logit_scale,
        final_logit_softcapping=official.final_logit_softcapping,
    )
    tiny = make_tiny_dflash2_inputs(Path(tmp) / "test", geometry=cfg, seed=17)
    model = load_dflash2_control(tiny.source, tiny.baseline, tiny.target_tables, gate_up_bits=8)
    cap, windows, _ = tiny.corpus.sample(0)
    anchors = tuple(w.anchor for w in windows[:2])
    h = model.group_hidden(cap.features, cap.tokens, anchors, slots=4, fused=False)
    raw = torch.nn.functional.linear(h.to(model.lm_head.dtype), model.lm_head).float()
    assert torch.equal(raw, model.scores(h))
    assert not torch.equal(raw, 20 * torch.tanh(raw * target["output_multiplier"] / 20))
    known = torch.tensor([cap.tokens[i] for i in anchors])
    cands, scores, packed = model.selector_lattice(h, known)
    gate = model.selector_hidden(h.flatten(0, 1)).view(*h.shape[:2], cfg.selector_rank)
    walks = []
    for b, anchor in enumerate(known):
        pred = anchor
        walked = []
        for j in range(1, h.shape[1]):
            vals, ids = raw[b, j].topk(cfg.selector_top_k)
            corrected = vals + model.selector_successor[ids] @ (
                model.selector_predecessor[pred] * gate[b, j]
            )
            pred = ids[corrected.argmax()]
            walked.append(int(pred))
        walks.append(walked)
    assert [list(row) for row in greedy_walk_lattice(cands, scores)] == walks
    print(
        "PASS both assistant configs, pilot metadata, original target scaling, GGUF reload, raw logits and selector walk"
    )
