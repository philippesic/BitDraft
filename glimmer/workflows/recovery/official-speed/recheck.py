import json
import sys
import time
from pathlib import Path

import accelerate_nv as fast
import pilot
import torch
from bench import emit, generate, pack_check, stats


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    tok, item = pilot.prepare()
    regular = list(item.prompt)
    high = list(
        tok.tokenize(
            tok.render(
                [
                    dict(
                        role="user",
                        content="List the first twenty squares in increasing order and give their sum.",
                    )
                ],
                [],
                reasoning_effort="high",
            )
        )
    )
    start = time.perf_counter()
    net, head = fast.load(pilot)
    torch.cuda.synchronize()
    emit("loaded", sec=time.perf_counter() - start, **stats())
    pack_check(net)
    rows = [
        json.loads(line[8:])
        for line in Path(__file__).with_name("speednv03.log").read_text().splitlines()
        if line.startswith("measure ")
    ]
    controls = {(row["prompt"], row["n"]): row for row in rows if row["name"] == "cpu"}
    for arg in sys.argv[1:]:
        length, cap = arg.split("/")
        if length == "high":
            prompt = high
        else:
            n = int(length)
            assert n >= len(regular)
            filler = ([328, 19669, 9586, 1910, 290, 1416, 220, 3763] * (n // 8 + 1))[
                : n - len(regular)
            ]
            prompt = regular[:-20] + filler + regular[-20:]
        result = generate(net, head, prompt, int(cap), "defer", clear_cache=False)
        key = (len(prompt), len(result["tokens"]))
        ref = controls[key]
        assert json.loads(json.dumps(result)) == {k: ref[k] for k in result}, key
        emit("rechecked", prompt=key[0], decisions=key[1], stop="eos" if ref["eos"] else "cap")
    print("speed complete")


if __name__ == "__main__":
    main()
