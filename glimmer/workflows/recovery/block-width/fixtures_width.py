from pathlib import Path

import reviewed_input
import torch
from sealed_input import require
from source_rows import reopen

from assets import digest
from bitdraft.io import read_json

D = Path(__file__).resolve().parent
REF = D.parent / "reviewed-projection"
MODE = "greedy_prefix"
PLAN = "837e1c971775f672ffa850da85d2f75f61a80d9f80f38c36c0edda3fe20e009b"
PIN = "a66dcaa13f375ee6020c66bc1021f49ace86f1817a661abae5f6e09c5496b852"


def rows():
    require(digest(REF / "plan.json") == PLAN and digest(REF / "synth01.json") == PIN, "source")
    plan = read_json(REF / "plan.json")
    ref = read_json(REF / "synth01.json")
    require(ref["plan"] == PLAN and ref["mask"] == "abs(q-k)<2048", "reviewed receipt")
    fixtures = []
    for suite, indices in [("short02", [0, 3]), ("mixed01", [0, 3, 4])]:
        for idx, prior in zip(indices, ref["suites"][suite][MODE], strict=True):
            entry = plan[suite][idx]
            require(
                entry["meta"] == prior["meta"]
                and entry["meta"]["mode"] == MODE
                and entry["meta"]["index"] == idx,
                "fixture",
            )
            ex = reopen(reviewed_input.WRITER / "synthetic" / suite, entry, True)
            fixtures.append((f"{suite}.{idx}", ex, prior))
    require(
        torch.equal(fixtures[0][1].raw, fixtures[-1][1].raw)
        and torch.equal(fixtures[0][1].tokens, fixtures[-1][1].tokens),
        "repeat",
    )
    require(len({e.meta["tokens_sha256"] for _, e, _ in fixtures}) == 4, "unique")
    return ref, fixtures


def visibility(a, w, keep, device):
    pos = torch.arange(a + w, device=device)
    return (((pos[a:, None] - pos[None, :]).abs() < 2048) & (pos[None, :] < a + keep))[None, None]
