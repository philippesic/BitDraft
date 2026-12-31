import struct

import arithmetic as cpu
import torch
import torch.nn.functional as F

from artifacts.recovery.compression.assets import OUT, TABLES, D, V
from artifacts.recovery.trainer.dflash2_model import greedy_walk_lattice


def logits(h, cfg, match):
    chunks = []
    with (OUT / (TABLES[1] + ".bf16")).open("rb") as f:
        for start in range(0, V, 2048):
            count = min(2048, V - start)
            buf = bytearray(count * D * 2)
            assert f.readinto(buf) == len(buf)
            w = torch.frombuffer(buf, dtype=torch.bfloat16).view(count, D)
            chunks.append(cpu.linear(h, w) if match else F.linear(h.bfloat16(), w).float())
        assert not f.read(1)
    raw = torch.cat(chunks, -1)
    if match:
        return cpu.softcap(raw, cfg)
    cap = cfg.final_logit_softcapping
    return cap * torch.tanh(raw * cfg.logit_scale / cap)


def selector(h, scores, anchor, weight, match):
    w = weight("selector_hidden.weight", raw=True)
    gate = cpu.linear(h, w) if match else F.linear(h, w.float())
    unary, cand = scores.topk(16)
    prev = weight("selector_predecessor.weight", raw=True)[cand[:-1]].float()
    succ = weight("selector_successor.weight", raw=True)[cand[1:]].float()
    prev[0] = weight("selector_predecessor.weight", raw=True)[anchor].float()
    cond = prev * gate[1:, None]
    if match:
        first = cpu.grouped(cond[:1, :1], succ[:1], lanes=4)
        rest = cpu.grouped(cond[1:], succ[1:])
        correction = torch.cat([first.expand(1, 16, 16), rest])
    else:
        first = cond[:1, :1] @ succ[:1].transpose(1, 2)
        rest = cond[1:] @ succ[1:].transpose(1, 2)
        correction = torch.cat([first.expand(1, 16, 16), rest])
    lattice = torch.zeros(16, D)
    lattice[1:, :16] = cand[1:]
    lattice[1:, 16:272] = (correction + unary[1:, None]).reshape(15, 256)
    return lattice


def walk(lattice):
    ids = lattice[:, :16].long().view(1, 16, 16)
    scores = lattice[:, 16:272].reshape(1, 16, 16, 16)
    return torch.tensor(greedy_walk_lattice(ids, scores)[0])


def baseline(tag):
    with (OUT / (tag + "-output.bin")).open("rb") as f:
        assert struct.unpack("<Iiiii", f.read(20)) == (0x4F324644, 16, D, V, 1)
        data = [
            torch.frombuffer(bytearray(f.read(16 * n * 4)), dtype=torch.float32).reshape(16, n)
            for n in (D, V, D)
        ]
        assert not f.read(1)
    return data


def align(lattice, target):
    order = target[1:, :16, None] == lattice[1:, None, :16]
    assert (order.sum(-1) == 1).all() and (order.sum(-2) == 1).all()
    successor = order.long().argmax(-1)
    predecessor = torch.cat([torch.arange(16)[None], successor[:-1]])
    scores = lattice[1:, 16:272].reshape(15, 16, 16)
    rows = scores[torch.arange(15)[:, None, None], predecessor[:, :, None], successor[:, None, :]]
    out = lattice.clone()
    out[1:, :16] = lattice[1:, :16].gather(1, successor)
    out[1:, 16:272] = rows.reshape(15, 256)
    return out
