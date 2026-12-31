import argparse
import re

import bridge
from prompts import require

import inputs
import store
from capture import Engine


def local(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise argparse.ArgumentTypeError("use a plain local name")
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "generate", "verify", "replay"])
    parser.add_argument("name", type=local)
    parser.add_argument("--review", required=True, type=local)
    for kind in ("audit", "review", "screen"):
        parser.add_argument(f"--{kind}-sha256", required=True)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--features", choices=["raw", "fused"], required=True)
    parser.add_argument("--head", choices=["streamed", "resident"], default="streamed")
    parser.add_argument("--budget-gib", type=int, required=True)
    args = parser.parse_args()
    require(
        args.max_new is None or (args.action == "generate" and args.max_new > 0),
        "max-new requires generate and positive bound",
    )
    pins = dict(audit=args.audit_sha256, review=args.review_sha256, screen=args.screen_sha256)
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
    runtime = inputs.runtime()
    spec = store.specification(data, runtime, inputs.packages(), args.features, args.head)
    if args.action != "plan":
        runs = inputs.HERE / "runs"
        if args.action == "generate":
            runs.mkdir(exist_ok=True)
        require(not runs.is_symlink(), "redirected runs")
        store.run(runs / args.name, data, spec, args.action, budget, Engine, args.max_new)
    print("writer complete")


if __name__ == "__main__":
    main()
