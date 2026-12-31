from types import SimpleNamespace

import torch as t
from torch import nn

from assets import TAPS, require


def hf_check(raw, tokens, anchor, noise_ids, positions):
    from transformers import GenerationConfig, MuseGlimmerAssistantConfig
    from transformers.generation.candidate_generator import DFlashTokenCandidateGenerator

    class Probe:
        config = MuseGlimmerAssistantConfig()
        device = t.device("cpu")

        def __call__(self, noise_embeds, context_hidden_states, position_ids, **kwargs):
            require(
                t.equal(noise_ids, noise_embeds)
                and t.equal(raw[:anchor][None], context_hidden_states)
                and t.equal(position_ids, positions),
                "HF alignment",
            )
            return SimpleNamespace(last_hidden_state=t.eye(16)[None])

    gen = DFlashTokenCandidateGenerator(
        Probe(),
        nn.Identity(),
        nn.Linear(16, 16, bias=False),
        GenerationConfig(max_length=anchor + 32, do_sample=False),
    )
    nn.init.eye_(gen.main_model_output_embeddings.weight)
    hidden = {i + 1: chunk[None] for i, chunk in zip(TAPS, raw.chunk(5, -1), strict=True)}
    ids = tokens[: anchor + 1][None]
    out, _ = gen.get_candidates(
        ids,
        dict(position_ids=t.arange(anchor + 1)[None], attention_mask=None),
        SimpleNamespace(hidden_states=hidden),
        False,
        0,
    )
    require(
        t.equal(out[:, : anchor + 1], ids) and out[0, anchor + 1 :].tolist() == list(range(1, 16)),
        "HF anchor not excluded",
    )


def selector_check(model, hidden, logits, anchors, proposals, candidates):
    selector = model.candidate_selector
    require(t.isfinite(logits).all(), "nonfinite output")
    values = logits.gather(-1, candidates)
    require(t.equal(values.sort(-1).values, logits.topk(16).values.flip(-1)), "top16 mismatch")
    pred = t.cat((anchors[:, None], proposals[:, :-1]), dim=1)
    gated = selector.predecessor_codebook.weight[pred] * (
        hidden @ selector.hidden_projection.weight.T
    )
    succ = selector.successor_codebook.weight[candidates]
    correction = t.bmm(gated.reshape(-1, 1, 256), succ.view(-1, 16, 256).transpose(1, 2)).view_as(
        values
    )
    scores = values + correction
    walk = candidates.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
    require(t.isfinite(scores).all() and t.equal(walk, proposals), "selector predecessor mismatch")
