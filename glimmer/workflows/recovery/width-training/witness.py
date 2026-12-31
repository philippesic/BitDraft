from __future__ import annotations

import math
import sys
from collections import Counter
from contextlib import contextmanager

import torch
from torch.nn import functional as F
from trainer.dflash2_model import DFlash2Control, DFlash2Layer, dflash2_conv
from trainer.dflash2_trainer import DFlash2Trainer


class Witness:
    def __init__(self, capture, windows, width, depth, piece):
        self.cap = capture
        self.starts = [w.anchor for w in windows]
        self.width = width
        self.depth = depth
        self.piece = piece
        self.counts = Counter()
        self.reference = []
        self.offset = 0
        self.scored = 0
        self.grad = None
        self.hidden = []
        self.weights = []
        self.targets = []

    def begin(self, args):
        n = self.counts["pieces"] * self.piece
        self.anchors = self.starts[n : n + self.piece]
        assert list(args["anchors"]) == self.anchors
        assert args["slots"] == self.width and not args["fused"]
        assert args["features"] is self.cap.features and args["tokens"] == self.cap.tokens
        self.counts["pieces"] += 1

    def embedding(self, args):
        expected = torch.full((len(self.anchors), self.width), 201818)
        expected[:, 0] = torch.tensor([self.cap.tokens[a] for a in self.anchors])
        assert torch.equal(args["input"], expected.flatten())
        self.counts["embedded"] += expected.numel()

    def attend(self, args):
        starts = torch.tensor(self.anchors)[:, None]
        pos = starts + torch.arange(self.width)
        assert torch.equal(args["positions"], pos)
        keys = torch.arange(max(self.anchors))
        allowed = (keys < starts[:, :, None]) & (pos[:, :, None] - keys < 2048)
        assert torch.equal(args["allowed"], allowed)
        assert torch.equal(
            args["slot_allowed"], torch.ones(self.width, self.width, dtype=torch.bool)
        )
        self.counts["attend"] += 1

    def conv(self, args):
        assert (args["block_size"], args["n_blocks"]) == (self.width, len(self.anchors))
        self.counts["conv"] += 1

    def group(self, result):
        assert result.shape == (len(self.anchors), self.width, 32)
        result.register_hook(self.hidden_backward)
        self.hidden.append(result.detach()[:, 1 : self.depth + 1].flatten(0, 1))
        self.offset = 0

    def hidden_backward(self, grad):
        nonzero = grad.abs().amax(dim=-1) > 0
        expected = torch.zeros_like(nonzero)
        expected[:, 1 : self.depth + 1] = True
        assert torch.equal(nonzero, expected)
        self.counts["hidden_backward"] += int(nonzero.sum())

    def labels(self, result):
        rows, labels, weights = result
        expected = [
            i * self.width + j for i in range(len(self.anchors)) for j in range(1, self.depth + 1)
        ]
        assert rows.tolist() == expected
        self.gold = [self.cap.tokens[a + j] for a in self.anchors for j in range(1, self.depth + 1)]
        assert labels.tolist() == self.gold
        raw = [math.exp(-j / 7) for j in range(self.depth)]
        self.expected = [x / sum(raw) / len(self.starts) for x in raw] * len(self.anchors)
        torch.testing.assert_close(weights, torch.tensor(self.expected), atol=2e-8, rtol=0)
        self.weights.extend(weights.tolist())
        self.targets.extend(self.gold)
        self.counts["labels"] += len(labels)

    def head(self, args):
        x = args["hidden"]
        assert torch.equal(x, self.hidden[-1][self.offset : self.offset + len(x)])
        self.scored += len(x)
        self.counts["head"] += 1

    def ce(self, args, result):
        logits, labels = args["input"].detach(), args["target"]
        end = self.offset + len(labels)
        assert logits.shape == (len(labels), 202048)
        assert labels.tolist() == self.gold[self.offset : end]
        expected = torch.tensor(self.expected[self.offset : end])
        result.register_hook(lambda grad: self.backward(grad, expected))
        values = logits.logsumexp(-1) - logits[torch.arange(len(labels)), labels]
        self.reference.extend((values.double() * expected).tolist())
        self.offset = end

    def backward(self, grad, expected):
        torch.testing.assert_close(grad, expected, atol=2e-8, rtol=0)
        self.counts["backward"] += len(grad)

    def before_clip(self, args):
        if self.counts["pieces"] == math.ceil(len(self.starts) / self.piece):
            params = args["self"].model.parameters()
            self.grad = torch.cat([p.grad.flatten() for p in params if p.grad is not None]).clone()

    @contextmanager
    def watch(self):
        calls = {
            DFlash2Control.group_hidden.__code__: self.begin,
            F.embedding.__code__: self.embedding,
            DFlash2Layer.attend.__code__: self.attend,
            dflash2_conv.__code__: self.conv,
            DFlash2Control.scores.__code__: self.head,
        }

        def observe(frame, event, value):
            code = frame.f_code
            if event == "call" and code in calls:
                calls[code](frame.f_locals)
            elif event == "return" and value is not None:
                if code is DFlash2Control.group_hidden.__code__:
                    self.group(value)
                elif code is DFlash2Trainer._label_tensors.__code__:
                    self.labels(value)
                elif code is F.cross_entropy.__code__:
                    self.ce(frame.f_locals, value)
                elif code is DFlash2Trainer.group_loss.__code__:
                    self.before_clip(frame.f_locals)

        assert sys.getprofile() is None
        sys.setprofile(observe)
        try:
            yield
        finally:
            sys.setprofile(None)

    def verify(self, loss, norm):
        pieces = math.ceil(len(self.starts) / self.piece)
        c = self.counts
        assert c["conv"] == 4 * pieces and c["attend"] == c["pieces"] == pieces
        assert (
            c["labels"]
            == c["backward"]
            == c["hidden_backward"]
            == self.scored
            == len(self.starts) * self.depth
        )
        assert c["embedded"] == len(self.starts) * self.width
        assert len(self.reference) == len(self.weights) == len(self.targets) == self.scored
        assert math.isclose(sum(self.weights), 1.0, abs_tol=2e-7)
        assert abs(loss - sum(self.reference)) < 4e-6
        assert (
            self.grad is not None
            and norm > 0
            and math.isclose(float(self.grad.double().norm()), norm, rel_tol=2e-6)
        )
