import hashlib
import random
import re
import time
from dataclasses import dataclass

import torch
from glimmer_writer.spec import (
    GLIMMER_EOG_IDS,
    GLIMMER_FORBIDDEN_ANSWER_IDS,
    GLIMMER_HF_TARGET_LAYER_IDS,
    GLIMMER_INTERIOR_CONTROL_IDS,
    GLIMMER_VOCAB_SIZE,
)
from prompts import require
from safetensors import safe_open

from inputs import ASSISTANT, MODEL, PILOT

SETTINGS = dict(
    engine="MuseGlimmerTextModel.sdpa",
    attention="W4A16_NVFP4",
    mlp="native.scaled_mm.NVFP4",
    kv="BF16",
    batch=1,
    schedule="fresh-cache full-prompt then one stored answer token per call",
    hf_outputs=list(GLIMMER_HF_TARGET_LAYER_IDS),
    encoder_norm_eps=1e-5,
    eog=sorted(GLIMMER_EOG_IDS),
    logits="BF16 multiplier then tanh softcap",
    output_multiplier=0.19611613513818404,
    final_logit_softcapping=20.0,
    raw="BF16 concatenated in HF output order",
    fused="BF16 assistant NVFP4 fc before hidden_norm",
    greedy="argmax first id",
    sampled="CPU float64 temperature softmax, descending stable, inclusive top-p crossing, no top-k, random.Random(seed) per row",
    supervision="all stored generated tokens including routes and reasoning, terminal EOG excluded",
)
MASKS = (
    "answer",
    "reasoning",
    "user",
    "commentary",
    "tool",
    "unknown",
    "routing",
    "control",
    "next_answer",
)


def boundaries(item, ids, tok, stopped):
    start = len(item.prompt)
    masks = {name: torch.zeros(len(ids), dtype=torch.bool) for name in MASKS}
    masks["answer"][start:] = True
    masks["next_answer"][start - 1 : len(ids) - 1] = True
    masks["control"][start:] = torch.tensor([i >= 200000 for i in ids[start:]], dtype=torch.bool)
    messages = []
    i = start
    while i < len(ids):
        first = i
        prefix = " to=" if i == start else "assistant to="
        if i != start:
            if ids[i] == 200022:
                i += 1
            else:
                prefix = None
        header = i
        while i < len(ids) and ids[i] not in (200007, 200023):
            i += 1
        text = tok.backend.decode(ids[header:i], skip_special_tokens=False)
        recipient = None
        if i < len(ids) and ids[i] == 200023:
            if (
                prefix
                and text.startswith(prefix)
                and re.fullmatch(r"[^\s<>|=]+", text[len(prefix) :])
            ):
                recipient = text[len(prefix) :]
            i += 1
        masks["routing"][first:i] = True
        body = i
        while i < len(ids) and ids[i] != 200007:
            if ids[i] >= 200000:
                recipient = None
            i += 1
        kind = {
            None: "unknown",
            "self": "reasoning",
            "commentary": "commentary",
            "user": "user",
        }.get(recipient, "tool")
        masks[kind][body:i] = True
        messages.append(
            dict(
                header=[first, body],
                content=[body, i],
                recipient=recipient,
                kind=kind,
                end="eom" if i < len(ids) else ("eog" if stopped else "limit"),
            )
        )
        if i < len(ids):
            masks["routing"][i] = True
            i += 1
    return messages, masks


def choose(logits, item, rng):
    require(
        logits.numel() == GLIMMER_VOCAB_SIZE and torch.isfinite(logits).all().item(),
        "invalid target logits",
    )
    if item.temperature == 0:
        return int(logits.argmax())
    scores, ids = torch.sort(logits.flatten().cpu().double(), descending=True, stable=True)
    cumulative = (scores / item.temperature).softmax(0).cumsum(0)
    last = min(len(ids) - 1, int(torch.searchsorted(cumulative, item.top_p)))
    threshold = rng.random() * float(cumulative[last])
    return int(ids[min(last, int(torch.searchsorted(cumulative, threshold, right=True)))])


def raw_bytes(x):
    return x.contiguous().view(torch.uint8).numpy()


@dataclass
class Sample:
    generated: list
    feature: torch.Tensor
    raw_sha256: str
    logits_sha256: str
    counts: dict


def valid_token(token):
    require(
        type(token) is int
        and (0 <= token < 200000 or token in GLIMMER_INTERIOR_CONTROL_IDS | GLIMMER_EOG_IDS)
        and token not in GLIMMER_FORBIDDEN_ANSWER_IDS,
        "unexpected target token",
    )


class Engine:
    @torch.inference_mode()
    def __init__(self, head):
        import pilot as p

        self.p = p
        require(
            p.p == MODEL
            and p.a == ASSISTANT
            and p.taps == GLIMMER_HF_TARGET_LAYER_IDS
            and p.root == PILOT
            and p.cfg["output_multiplier"] == SETTINGS["output_multiplier"]
            and p.cfg["final_logit_softcapping"] == SETTINGS["final_logit_softcapping"]
            and torch.cuda.get_device_capability() == (12, 0),
            "pilot or CUDA mismatch",
        )
        self.net, self.head = p.load()
        for layer in self.net.modules():
            if isinstance(layer, p.Packed) and layer.act is not None:
                layer.sw = p.native.blocked(layer.s)
                del layer.s
        if head == "resident":
            self.head.w, self.head.s = self.head.w.cuda(), self.head.s.cuda()
        require(
            self.head.w.is_cuda == self.head.s.is_cuda == (head == "resident"), "head placement"
        )
        self.fc = None
        p.log("loaded", head, torch.cuda.get_device_name(), torch.version.cuda)

    @torch.inference_mode()
    def generate(self, item, features, *, replay=None):
        p = self.p
        p.counts.clear()
        chunks = {i: [] for i in p.taps}
        hooks = []
        rng = random.Random(item.seed)
        ids, answer = item.prompt, []
        digest = hashlib.sha256()
        cache = None
        started = time.monotonic()
        try:
            for i in p.taps:
                if replay is None:
                    hooks.append(
                        self.net.layers[i + 1].register_forward_pre_hook(
                            lambda module, args, i=i: chunks[i].append(args[0].cpu())
                        )
                    )
                else:
                    hooks.append(
                        self.net.layers[i].register_forward_hook(
                            lambda module, args, output, i=i: chunks[i].append(output.cpu())
                        )
                    )
            for step in range(item.cap + 1):
                result = self.net(
                    input_ids=torch.tensor([ids], device="cuda"), cache=cache, use_cache=True
                )
                cache = result.cache
                require(cache is not None, "missing cache")
                if step == item.cap:
                    break
                logits = p.logits(self.head, result.last_hidden_state[:, -1:]).cpu()
                require(logits.dtype == torch.bfloat16, "unexpected logits dtype")
                digest.update(raw_bytes(logits))
                token = choose(logits, item, rng)
                valid_token(token)
                if replay is not None:
                    require(
                        step < len(replay) and token == replay[step], f"decision mismatch at {step}"
                    )
                answer.append(token)
                if token in GLIMMER_EOG_IDS:
                    break
                ids = [token]
                if step % 128 == 127:
                    p.log(
                        "generating", len(answer), "elapsed", round(time.monotonic() - started, 3)
                    )
        finally:
            for hook in hooks:
                hook.remove()
        del result, cache
        require(replay is None or answer == replay, "replay length changed")
        raw = torch.cat([torch.cat(chunks[i], 1) for i in p.taps], -1)[0]
        chunks.clear()
        n = len(item.prompt) + len(answer) - int(answer[-1] in GLIMMER_EOG_IDS)
        require(
            raw.shape == (n, 33280)
            and raw.dtype == torch.bfloat16
            and torch.isfinite(raw).all().item(),
            "tap capture failed",
        )
        raw_digest = hashlib.sha256(raw_bytes(raw)).hexdigest()
        value = raw
        if features == "fused":
            if self.fc is None:
                with safe_open(ASSISTANT / "model.safetensors", framework="pt") as f:
                    self.fc = p.Packed(f.get_tensor, "fc")
            value = self.fc(raw.cuda()).cpu()
        observed = {k: p.counts[k] for k in ("embedding_rows", "lm_head", "fc", "a4")}
        require(observed == counts(item, answer, features), "wrong native execution counts")
        return Sample(answer, value, raw_digest, digest.hexdigest(), observed)


def counts(item, answer, features):
    kept = len(answer) - int(answer[-1] in GLIMMER_EOG_IDS)
    return dict(
        embedding_rows=len(item.prompt) + kept,
        lm_head=len(answer),
        fc=int(features == "fused"),
        a4=156 * (1 + kept),
    )
