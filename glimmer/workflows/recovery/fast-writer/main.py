import argparse
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import bridge
import inputs
import store
from capture import Engine
from prompts import require


def local(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise argparse.ArgumentTypeError("use a plain local name")
    return name


def synthetic(runtime, suite, first, count):
    import fixtures

    with TemporaryDirectory(dir=inputs.HERE) as tmp:
        data = fixtures.example(Path(tmp), first, count, mixed=suite == "mixed")
    runtime["fixture"] = dict(suite=suite, sha256=inputs.sha256_file(Path(fixtures.__file__)))
    return data


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "generate", "verify", "replay"])
    parser.add_argument("name", type=local)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--review", type=local)
    source.add_argument("--synthetic", choices=["short", "mixed"])
    for kind in ("audit", "review", "screen"):
        parser.add_argument(f"--{kind}-sha256")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--features", choices=["raw", "fused"], default="raw")
    parser.add_argument("--head", choices=["resident"], default="resident")
    parser.add_argument("--budget-gib", type=int, required=True)
    args = parser.parse_args()
    require(
        args.max_new is None or (args.action == "generate" and args.max_new > 0),
        "max-new requires generate and positive bound",
    )
    pins = dict(audit=args.audit_sha256, review=args.review_sha256, screen=args.screen_sha256)
    runtime = inputs.runtime()
    if args.synthetic:
        require(all(v is None for v in pins.values()), "synthetic fixtures take no review digests")
        data = synthetic(runtime, args.synthetic, args.first, args.count)
        store.log(
            "fixture",
            lengths=[len(i.prompt) for i in data.items],
            sampled=[bool(i.temperature) for i in data.items],
        )
    else:
        require(
            all(v and re.fullmatch("[0-9a-f]{64}", v) for v in pins.values()),
            "supply three independent SHA-256 pins",
        )
        data = inputs.review(bridge.HERE / args.review, bridge.AUDIT, pins, args.first, args.count)
    budget = args.budget_gib * store.GIB
    plan = store.capacity(data, args.features)
    store.log(
        "plan",
        **plan,
        first=args.first,
        count=args.count,
        budget_bytes=budget,
        isolation_certified=False,
    )
    if args.action == "plan":
        store.check_budget(inputs.HERE, plan["planned_bytes"], budget)
    spec = store.specification(data, runtime, inputs.packages(), args.features, args.head)
    if args.action != "plan":
        runs = inputs.HERE / ("synthetic" if args.synthetic else "runs")
        if args.action == "generate":
            runs.mkdir(exist_ok=True)
        require(not runs.is_symlink(), "redirected runs")
        complete = store.run(
            runs / args.name, data, spec, args.action, budget, Engine, args.max_new
        )
        store.log("session", sealed=complete, seconds=time.monotonic() - start)
    print("writer complete")


if __name__ == "__main__":
    main()
