import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from bitdraft.io import file_ref, read_json, write_json

ROOT = Path("artifacts/broad-1227")
SPECIAL = {"agentic", "tools", "structured"}
CONTROLS = {
    "B": "A",
    "C": "A",
    "D": "A",
    "min3": "balanced",
    "tails": "min3",
    "tailmatch": "tailcontrol",
    "large": "half",
    "large14": "half",
    "large2": "half",
    "packed": "large",
    "stride": "packed",
    "mix": "mixcontrol",
    **dict.fromkeys(
        (
            "early",
            "steep",
            "reach",
            "miss",
            "split",
            "split50",
            "down",
            "downstrong",
            "gatecomp",
            "downcomp",
            "gate",
            "gatestrong",
            "jointgain",
        ),
        "balanced",
    ),
}


def ratio(rows, mode):
    if mode == "native":
        return np.array(
            [(r["native"]["accepted"], r["native"]["proposed"]) for r in rows], dtype=float
        )
    if mode == "http":
        return np.array([(r["tokens"], r["wall_seconds"]) for r in rows], dtype=float)
    key = {"reach": "prefix", "ce": "loss", "top": "top"}[mode]
    return np.array(
        [(sum(r[key]), r["n"] * (1 if mode == "reach" else 3)) for r in rows], dtype=float
    )


def score(x):
    return x[..., 0] / x[..., 1]


def summarize(data, mode, scope, adjust):
    bundles = []
    roster = None
    for left, right in data:
        a, b = (
            {
                (r["category"], r["group"]): r
                for r in rows
                if scope == "all"
                or (scope == "general" and r["category"] not in SPECIAL)
                or r["category"] == scope
            }
            for rows in (left, right)
        )
        assert a.keys() == b.keys()
        if roster is None:
            roster = sorted(a)
        assert sorted(a) == roster and len({g for _, g in roster}) == len(roster)
        if not roster:
            return {}
        bundles.append([ratio([x[k] for k in roster], mode) for x in (a, b)])
    counts = Counter(k[0] for k in roster)
    rng = np.random.default_rng(31701)
    idx = np.concatenate(
        [
            rng.choice([i for i, k in enumerate(roster) if k[0] == c], (10000, n))
            for c, n in sorted(counts.items())
        ],
        axis=1,
    )
    values = np.asarray(bundles)
    center = score(values.sum(axis=2))
    draws = np.concatenate(
        [score(values[:, :, i, :].sum(axis=3)) for i in np.array_split(idx, 20)], axis=2
    )
    deltas = (draws[:, 1] - draws[:, 0]).mean(0)
    assert np.isfinite(deltas).all()
    return dict(
        groups=len(roster),
        seeds=len(data),
        control=center[:, 0].tolist(),
        variant=center[:, 1].tolist(),
        differences=(center[:, 1] - center[:, 0]).tolist(),
        effect=float((center[:, 1] - center[:, 0]).mean()),
        marginal=np.quantile(deltas, [0.025, 0.975]).tolist(),
        adjusted=np.quantile(deltas, [0.025 / adjust, 1 - 0.025 / adjust]).tolist(),
    )


def check_fit(base):
    result = read_json(base / "result.json")
    assert result["plan"] == file_ref(base / "plan.json")
    for key in ["input", "diag", "compact"]:
        if key in result:
            assert file_ref(Path(result[key]["path"])) == result[key]
    groups = read_json(base / "plan.json")["groups"]
    rows = result["exposure"]
    assert [(r[0], r[1]) for r in rows] == [(i, len(ids)) for i, ids in groups]
    assert (
        sum(r[2] for r in rows) == result["shape"]["labels"] == result["clocks"]["observed_labels"]
    )
    assert len({(i, k) for i, ids in groups for k in ids}) == result["shape"]["windows"]
    assert all(np.isfinite(r[-2:]).all() for r in rows)
    if result["training_path"] != "reference":
        assert result["counters"]["adam"] == len(groups)
        assert result["counters"]["tf32_calls"] == 18 * result["pieces"]
    assert result["pieces"] == len(result["physical"])
    return result


def compare(arms, params):
    pairs = [(k, v) for k, v in CONTROLS.items() if k in arms and v in arms]
    result = {}
    for variant, control in pairs:
        a = arms[control]
        b = arms[variant]
        assert set(a) == set(b)
        for seed in a:
            assert a[seed]["diag"] == b[seed]["diag"]
            if variant not in (
                "gatecomp",
                "downcomp",
                "gate",
                "gatestrong",
                "down",
                "downstrong",
                "jointgain",
            ):
                assert a[seed]["initial_state"] == b[seed]["initial_state"]
            if variant in ("large", "large14", "large2"):
                assert a[seed]["physical"] == b[seed]["physical"]
            if variant not in ("min3", "tails", "tailmatch"):
                assert a[seed]["shape"]["labels"] == b[seed]["shape"]["labels"]
        paired = [(a[k]["dev"], b[k]["dev"]) for k in sorted(a)]
        result[variant] = dict(
            control=control,
            **{
                scope: {
                    mode: summarize(paired, mode, scope, params.adjust)
                    for mode in ("reach", "ce", "top")
                }
                for scope in ("general", "tools", "agentic")
            },
        )
        g = result[variant]["general"]["reach"]
        print(
            variant,
            control,
            "reach",
            np.round(g["differences"], 4),
            np.round(g["adjusted"], 4),
            "ce",
            round(result[variant]["general"]["ce"]["effect"], 4),
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--adjust", type=int, default=24)
    args = parser.parse_args()
    arms = {}
    for folder in sorted(args.path.glob("*/result.json")):
        fit = check_fit(folder.parent)
        key = fit["arm"]
        seed = fit["seed"]
        assert seed not in arms.setdefault(key, {})
        arms[key][seed] = fit
        print(
            key,
            seed,
            fit["shape"]["updates"],
            fit["shape"]["labels"],
            round(fit["summary"]["general"]["reach"], 4),
            round(fit["times"]["loop"], 2),
        )
    out = compare(arms, args)
    write_json(args.path / "comparisons.json", out)


if __name__ == "__main__":
    main()
