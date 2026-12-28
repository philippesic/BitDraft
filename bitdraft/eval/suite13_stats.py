from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bitdraft.eval.suite13 import SEED, Row, require
from bitdraft.eval.suite13_data import DEV_CAPS
from bitdraft.io import read_json, record, sequence

Matrix = NDArray[np.float64]
DRAWS = 10000


def subset(rows: list[Row], **keys: Any) -> list[Row]:
    return [r for r in rows if all(r[k] == v for k, v in keys.items())]


def totals(rows: list[Row]) -> Row:
    n = sum(r["n"] for r in rows)
    seconds = sum(r["wall"] / r["width"] for r in rows)
    p = sum(r["proposed"] for r in rows)
    a = sum(r["accepted"] for r in rows)
    rounds = sum(r.get("rounds", 0) for r in rows)
    latency = [r["seconds"] * 1000 for r in rows]
    require(
        n > 0
        and seconds > 0
        and 0 <= a <= p
        and (rows[0]["arm"] == "target" or p > 0)
        and (rows[0]["arm"] != "target" or (p == 0 and a == 0)),
        "invalid totals",
    )
    return dict(
        requests=len(rows),
        tokens=n,
        seconds=seconds,
        tps=n / seconds,
        accepted=a,
        proposed=p,
        acceptance=a / p if p else None,
        rounds=rounds or None,
        accepted_per_round=a / rounds if rounds else None,
        cap_hits=sum(r["hit"] for r in rows),
        latency_ms=np.percentile(latency, [50, 95]).tolist(),
    )


def coverage(rows: list[Row]) -> Row:
    full = totals(rows)
    result = {}
    for cat in sorted({r["category"] for r in rows}):
        part = subset(rows, category=cat)
        result[cat] = dict(
            prompts=len(part),
            acceptance=totals(part)["acceptance"],
            cap_hits=sum(r["hit"] for r in part),
            prompt_share=len(part) / len(rows),
            token_share=sum(r["n"] for r in part) / full["tokens"],
            time_share=sum(r["seconds"] for r in part) / full["seconds"],
            input_range=[min(r["input"] for r in part), max(r["input"] for r in part)],
            input_compression=np.percentile([r["compress"] for r in part], [10, 50, 90]).tolist(),
            subjects=dict(Counter(r["subject"] for r in part)),
            formats=dict(Counter(r["format"] for r in part)),
            sources=dict(Counter(r["family"] for r in part)),
        )
    return result


def stratum(r: Row) -> tuple[str, int]:
    return r["category"], r["seed"]


class Sample:
    def __init__(self, rows: list[Row], arms: list[str]) -> None:
        require(bool(arms) and arms[0] == "target", "first arm must be target")
        self.arms = arms
        self.cases = sorted(subset(rows, arm="target"), key=lambda r: r["id"])
        ids = [(r["id"], r["group"], stratum(r)) for r in self.cases]
        require(
            len(ids) == len({g for _, g, _ in ids}) and len(rows) == len(ids) * len(arms),
            "duplicate group or missing arm",
        )
        self.strata: dict[tuple[str, int], list[int]] = defaultdict(list)
        for i, r in enumerate(self.cases):
            self.strata[stratum(r)].append(i)
        matrix = []
        for arm in arms:
            part = sorted(subset(rows, arm=arm), key=lambda r: r["id"])
            require(
                [(r["id"], r["group"], stratum(r)) for r in part] == ids, "source pairs changed"
            )
            matrix.append([[r["n"], r["seconds"], r["accepted"], r["proposed"]] for r in part])
        self.values = np.asarray(matrix, dtype=np.float64).transpose(1, 0, 2).reshape(len(ids), -1)
        self.counts = Counter({k: len(v) for k, v in self.strata.items()})

    def weights(self, counts: Counter[tuple[str, int]], finite: bool = False) -> Matrix:
        require(self.strata.keys() == counts.keys(), "missing strata")
        rng = np.random.default_rng(SEED)
        weights = np.zeros((DRAWS, len(self.cases)))
        for k, indices in sorted(self.strata.items()):
            size = counts[k]
            if finite:
                require(size <= len(indices), "insufficient groups")
                chosen = rng.random((DRAWS, len(indices))).argsort(axis=1)[:, :size]
                weights[np.arange(DRAWS)[:, None], np.asarray(indices)[chosen]] = 1
            else:
                weights[:, indices] = rng.multinomial(
                    size, np.full(len(indices), 1 / len(indices)), DRAWS
                )
        return weights

    def evaluate(self, weights: Matrix) -> dict[str, Matrix]:
        totals = (weights @ self.values).reshape(len(weights), len(self.arms), 4)
        require(bool(np.all(totals[:, 0, 2:] == 0)), "target cannot speculate")
        require(bool(np.all(totals[:, 1:, 3] > 0)), "undefined draft acceptance")
        speeds = totals[:, :, 0] / totals[:, :, 1]
        acceptance = totals[:, 1:, 2] / totals[:, 1:, 3]
        result = {arm + "/acceptance": acceptance[:, i - 1] for i, arm in enumerate(self.arms) if i}
        for i, j in combinations(range(len(self.arms)), 2):
            key = self.arms[j] + "/" + self.arms[i]
            result[key + "/speed"] = speeds[:, j] / speeds[:, i]
            if i:
                result[key + "/difference"] = acceptance[:, j - 1] - acceptance[:, i - 1]
        return result

    def point(self) -> dict[str, float]:
        return {k: float(v[0]) for k, v in self.evaluate(np.ones((1, len(self.cases)))).items()}

    def intervals(self) -> Row:
        point = self.point()
        draws = self.evaluate(self.weights(self.counts))
        return {
            k: dict(
                estimate=point[k],
                ci95=np.quantile(v, [0.025, 0.975]).tolist(),
                simultaneous95=np.quantile(
                    v, [0.025 / len(draws), 1 - 0.025 / len(draws)]
                ).tolist(),
            )
            for k, v in draws.items()
        }

    def sensitivity(self) -> Row:
        result = {}
        for field in ("group", "family", "category"):
            names = sorted({r[field] for r in self.cases})
            if len(names) < 2:
                continue
            mask = np.asarray(
                [[r[field] != name for r in self.cases] for name in names], dtype=np.float64
            )
            point = self.point()
            metrics = {}
            for k, v in self.evaluate(mask).items():
                delta = deviation(v, point[k], k)
                metrics[k] = dict(maximum=float(delta.max()), omitted=names[int(delta.argmax())])
            result[field] = metrics
        return result


def deviation(values: Matrix, point: float, key: str) -> Matrix:
    return np.abs(values - point) * 100 / (point if key.endswith("/speed") else 1)


def errors(
    reference: Sample, counts: Counter[tuple[str, int]], finite: bool = False
) -> dict[str, float]:
    point = reference.point()
    draws = reference.evaluate(reference.weights(counts, finite))
    return {k: float(np.quantile(deviation(v, point[k], k), 0.95)) for k, v in draws.items()}


def candidate_comparison(reference: Sample, public: Sample) -> Row:
    require(
        {r["group"] for r in reference.cases}.isdisjoint(r["group"] for r in public.cases),
        "reference reused",
    )
    full = reference.point()
    return dict(
        scope="descriptive only, reference informed candidate size",
        public=len(public.cases),
        reference=len(reference.cases),
        observed={
            k: float(deviation(np.asarray([v]), full[k], k)[0]) for k, v in public.point().items()
        },
        with_replacement_p95=errors(reference, public.counts),
        without_replacement_p95=errors(reference, public.counts, True)
        if all(n < reference.counts[k] for k, n in public.counts.items())
        else None,
    )


def precision(reference: Sample, public: Sample, scenario: str) -> Row:
    limit = 3 if scenario == "general" else 5
    independent = reference.point()
    observed = {
        k: float(deviation(np.asarray([v]), independent[k], k)[0])
        for k, v in public.point().items()
    }
    trials = []
    for factor in (1, 2, 3):
        counts = Counter({k: n * factor for k, n in public.counts.items()})
        if any(n > reference.counts[k] + public.counts[k] for k, n in counts.items()):
            break
        p95 = errors(reference, counts)
        passed = all(
            v <= limit for k, v in p95.items() if k.endswith(("/acceptance", "/target/speed"))
        )
        trials.append(dict(n=sum(counts.values()), p95=p95, passed=passed))
        if passed:
            break
    return dict(
        limit=limit,
        reference=len(reference.cases),
        observed=observed,
        without_replacement=errors(reference, public.counts, True),
        trials=trials,
        reference_sensitivity=reference.sensitivity(),
    )


def cap_summary(rows: list[Row], run: Path, arms: list[str]) -> Row:
    sequences = {}
    for arm in arms:
        for i, r in enumerate(subset(rows, arm=arm), 1):
            row = record(sequence(read_json(run / "dev" / f"b1-{arm}" / f"{i}.json")["rows"])[0])
            sequences[arm, r["id"], r["cap"]] = sequence(record(row["response"])["tokens"])
    result: Row = {}
    for scenario, caps in DEV_CAPS.items():
        by_cap = {}
        for j, cap in enumerate(caps):
            current = subset(rows, scenario=scenario, cap=cap)
            summary = {a: totals(subset(current, arm=a)) for a in arms}
            for arm, m in summary.items():
                m["vs_target"] = m["tps"] / summary["target"]["tps"]
                m["vs_stock"] = m["tps"] / summary["stock"]["tps"]
                if not j or arm == "target":
                    continue
                before = caps[j - 1]
                prior = {r["id"]: r for r in subset(rows, scenario=scenario, arm=arm, cap=before)}
                p = a = matched = extended = 0
                for r in subset(current, arm=arm):
                    key = r["id"]
                    early = sequences[arm, key, before]
                    later = sequences[arm, key, cap]
                    if later[: len(early)] != early:
                        continue
                    matched += 1
                    if len(later) <= len(early):
                        continue
                    extended += 1
                    p += r["proposed"] - prior[key]["proposed"]
                    a += r["accepted"] - prior[key]["accepted"]
                m["tail"] = dict(
                    previous=before,
                    prefix_matches=matched,
                    extended=extended,
                    additional_proposals=p,
                    additional_accepted=a,
                    acceptance=a / p if p > 0 and 0 <= a <= p else None,
                )
            by_cap[str(cap)] = summary
        result[scenario] = by_cap
    return result


def _wave_matrix(panel: list[Row], arms: list[str], width: int) -> Matrix:
    require(bool(arms) and arms[0] == "target", "first arm must be target")
    require({r["arm"] for r in panel} == set(arms), "unexpected concurrent arms")
    waves = sorted({r["wave"] for r in panel})
    require(len(waves) * width == 32, "missing concurrent wave")
    matrix = []
    seen: set[str] = set()
    for wave in waves:
        per_arm = []
        reference: dict[str, int] = {}
        for arm in arms:
            part = subset(panel, arm=arm, wave=wave)
            require(len(part) == width, "incomplete concurrent wave")
            tokens = {r["id"]: r["n"] for r in part}
            require(len(tokens) == width, "duplicate concurrent task")
            if arm == "target":
                require(not seen.intersection(tokens), "repeated concurrent task")
                seen.update(tokens)
                reference = tokens
            else:
                require(tokens == reference, "unpaired concurrent wave")
            walls = {r["wall"] for r in part}
            require(len(walls) == 1, "inconsistent wave wall time")
            wall = walls.pop()
            require(np.isfinite(wall) and wall > 0, "invalid wave wall time")
            per_arm.append(
                [
                    sum(tokens.values()),
                    wall,
                    sum(r["accepted"] for r in part),
                    sum(r["proposed"] for r in part),
                ]
            )
        matrix.append(per_arm)
    return np.asarray(matrix, dtype=np.float64)


def concurrent(rows: list[Row], arms: list[str]) -> Row:
    result = {}
    for width in (1, 2, 4, 8):
        panel = subset(rows, width=width)
        times = _wave_matrix(panel, arms, width)[:, :, 1]
        summary = {a: totals(subset(panel, arm=a)) for a in arms}
        weights = np.random.default_rng(SEED).multinomial(
            len(times), np.full(len(times), 1 / len(times)), DRAWS
        )
        seconds = weights @ times
        for i, a in enumerate(arms):
            summary[a]["vs_target"] = summary[a]["tps"] / summary["target"]["tps"]
            summary[a]["wave_ci95"] = np.quantile(
                seconds[:, 0] / seconds[:, i], [0.025, 0.975]
            ).tolist()
        result[str(width)] = summary
    return result


def _wave_evaluate(w: Matrix, values: Matrix, arms: list[str]) -> dict[str, Matrix]:
    agg = (w @ values).reshape(len(w), len(arms), 4)
    require(bool(np.all(agg[:, 0, 2:] == 0)), "target cannot speculate")
    require(bool(np.all(agg[:, 1:, 3] > 0)), "undefined draft acceptance")
    speeds = agg[:, :, 0] / agg[:, :, 1]
    acceptance = agg[:, 1:, 2] / agg[:, 1:, 3]
    out = {arm + "/acceptance": acceptance[:, i - 1] for i, arm in enumerate(arms) if i}
    for i, j in combinations(range(len(arms)), 2):
        key = arms[j] + "/" + arms[i]
        out[key + "/speed"] = speeds[:, j] / speeds[:, i]
        if i:
            out[key + "/difference"] = acceptance[:, j - 1] - acceptance[:, i - 1]
    return out


def concurrent_paired(rows: list[Row], arms: list[str]) -> Row:
    result: Row = {}
    for width in (1, 2, 4, 8):
        matrix = _wave_matrix(subset(rows, width=width), arms, width)
        values = matrix.reshape(len(matrix), len(arms) * 4)
        weights = np.asarray(
            np.random.default_rng(SEED).multinomial(
                len(matrix), np.full(len(matrix), 1 / len(matrix)), DRAWS
            ),
            dtype=np.float64,
        )
        point = {
            k: float(v[0])
            for k, v in _wave_evaluate(
                np.ones((1, len(matrix)), dtype=np.float64), values, arms
            ).items()
        }
        draws = _wave_evaluate(weights, values, arms)
        result[str(width)] = {
            k: dict(
                estimate=point[k],
                ci95=np.quantile(v, [0.025, 0.975]).tolist(),
                simultaneous95=np.quantile(
                    v, [0.025 / len(draws), 1 - 0.025 / len(draws)]
                ).tolist(),
            )
            for k, v in draws.items()
        }
    return result
