from metrics import prefix
from sealed_input import require

ARMS = ("bf16", "int8", "raw_int8", "original", "q4_k")


def lengths(trace):
    return [
        prefix([v == y for v, y in zip(row["proposals"], row["gold"], strict=True)])
        for row in trace
    ]


def paired(trace, reference):
    changes = []
    changed_ids = changed_sets = 0
    for row, base, k, old in zip(trace, reference, lengths(trace), lengths(reference), strict=True):
        a = row["anchor"]
        require(a == base["anchor"] and row["gold"] == base["gold"], "unmatched windows")
        changed_ids += sum(x != y for x, y in zip(row["proposals"], base["proposals"], strict=True))
        changed_sets += sum(
            set(x) != set(y) for x, y in zip(row["candidates"], base["candidates"], strict=True)
        )
        if k != old:
            j = min(k, old)
            miss = row if k < old else base
            changes.append(
                dict(
                    anchor=a,
                    reference=old,
                    variant=k,
                    position=a + 1 + j,
                    missed_in_top16=row["gold"][j] in miss["candidates"][j],
                )
            )
    return dict(
        changed_top16_sets=changed_sets,
        changed_proposals=changed_ids,
        shorter_prefixes=sum(c["variant"] < c["reference"] for c in changes),
        longer_prefixes=sum(c["variant"] > c["reference"] for c in changes),
        distinct_first_differences=sorted({c["position"] for c in changes}),
        changes=changes,
    )


def score(trace, reference, stored):
    matched = lengths(trace)
    eligible = [sum(len(row["gold"]) >= d for row in trace) for d in range(1, 16)]
    surviving = [sum(k >= d for k in matched) for d in range(1, 16)]
    full = eligible[-1]
    complete = [
        sum(k >= d for row, k in zip(trace, matched, strict=True) if len(row["gold"]) == 15)
        for d in range(1, 16)
    ]
    coverage = hits = unary = 0
    for row in trace:
        require(1 <= len(row["gold"]) <= 15, "censoring")
        for y, v, c, u in zip(
            row["gold"], row["proposals"], row["candidates"], row["unary"], strict=True
        ):
            require(len(set(c)) == len(c) == 16 and v in c, "invalid top16 or proposal")
            hits += y == v
            coverage += y in c
            unary += v != u
    walk = []
    cursor = 0
    while cursor < len(matched):
        walk.append(1 + matched[cursor])
        cursor += walk[-1]
    require(
        sum(surviving) == sum(matched) <= hits <= coverage <= sum(eligible)
        and len(matched) <= cursor <= stored,
        "score bounds",
    )
    return dict(
        anchors=len(trace),
        slots=sum(eligible),
        eligible=eligible,
        surviving=surviving,
        full_anchors=full,
        full_surviving=complete,
        target_in_top16=coverage,
        proposal_hits=hits,
        prefix_matches=sum(matched),
        by_anchor=matched,
        selector_vs_unary=unary,
        mean_anchor_plus_prefix=1 + sum(matched) / len(trace),
        full_mean_anchor_plus_prefix=1 + sum(complete) / full if full else None,
        nonoverlap_steps=walk,
        unscored_tail=stored - cursor,
        **paired(trace, reference),
    )


def reference_check(row, known):
    require(
        row["meta"]["tokens_sha256"] == known["tokens_sha256"]
        and row["meta"]["mode"] == "greedy_prefix"
        and row["meta"]["prompt"] == known["prompt"]
        and row["meta"]["stored"] == known["stored"],
        "reference stream",
    )
    for name in ("bf16", "int8"):
        trace = row["traces"][name]
        require(
            trace
            == [
                {k: v for k, v in x.items() if k != "target_scaled"} for x in known["traces"][name]
            ],
            "raw trace mismatch " + name,
        )
        s = row["scores"][name]
        mapped = dict(
            s,
            prefix_accepted=s["prefix_matches"],
            committed_by_anchor=[k + 1 for k in s["by_anchor"]],
            nonoverlap_commits=s["nonoverlap_steps"],
            mean_committed=s["mean_anchor_plus_prefix"],
            full_mean_committed=s["full_mean_anchor_plus_prefix"],
        )
        for k, v in known["summaries"][name].items():
            if k != "target_scaling_changes":
                require(mapped[k] == v, "metric mismatch " + k)
        st = known["storage"]
        drift = row["drift"][name]
        require(
            drift["changed_inputs"] == st["changed_inputs"][name]
            and drift["after_norm"] == st["after_norm"][name]
            and drift["before_cast"] == st["before_norm"][name],
            "storage drift mismatch",
        )
    require(row["codec"]["int8"]["sha256"] == known["storage"]["codec_sha256"], "codec mismatch")
