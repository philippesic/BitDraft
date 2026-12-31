from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("raw", "step2")
ENGINES = ("native", "python")
ROWS = {
    "leaves": list(range(147, 151)),
    "padded": list(range(2049, 2072)),
    "long": list(range(2048, 4033, 64)),
}
FIRSTS = {f"{k}-{v[0]}" for k, v in ROWS.items()}
ALL = [f"{k}-{a}" for k, v in ROWS.items() for a in v]
QUICK = [f"{k}-{v[round(i * (len(v) - 1) / 3)]}" for k, v in ROWS.items() for i in range(4)]
assert len(ALL) == 59 and len(set(QUICK)) == 12 and FIRSTS <= set(QUICK)


def grid(keys):
    for key in keys:
        for w in (16, 4, 6) if key in FIRSTS else (4, 6):
            yield key, w


def location(folder, model, engine, key, w):
    return folder / model / f"{key}-{w}-{engine}.json"
