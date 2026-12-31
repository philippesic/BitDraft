from itertools import takewhile


def prefix(matches):
    return sum(takewhile(bool, matches))


def summary(traces, reference, stored):
    eligible = [0] * 15
    surviving = [0] * 15
    full_surviving = [0] * 15
    changed_sets = changed_ids = coverage = hits = accepted = unary_changed = scaled_changed = 0
    lost = gained = 0
    committed = []
    for row, base in zip(traces, reference, strict=True):
        gold = row["gold"]
        assert gold == base["gold"] and 1 <= len(gold) <= 15
        length = prefix([v == y for v, y in zip(row["proposals"], gold, strict=True)])
        old = prefix([v == y for v, y in zip(base["proposals"], gold, strict=True)])
        committed.append(length + 1)
        accepted += length
        lost += length < old
        gained += length > old
        for j, y in enumerate(gold):
            eligible[j] += 1
            surviving[j] += length > j
            full_surviving[j] += len(gold) == 15 and length > j
            cand = set(row["candidates"][j])
            guess = row["proposals"][j]
            assert len(cand) == 16 and guess in cand
            coverage += y in cand
            hits += guess == y
            unary_changed += guess != row["unary"][j]
            scaled_changed += guess != row["target_scaled"][j]
            changed_sets += cand != set(base["candidates"][j])
            changed_ids += guess != base["proposals"][j]
    rounds = []
    cursor = 0
    while cursor < len(committed):
        rounds.append(committed[cursor])
        cursor += rounds[-1]
    assert sum(surviving) == accepted and accepted <= hits <= coverage <= sum(eligible)
    assert len(committed) <= cursor <= stored
    full = eligible[-1]
    return dict(
        anchors=len(traces),
        slots=sum(eligible),
        target_in_top16=coverage,
        proposal_hits=hits,
        prefix_accepted=accepted,
        eligible=eligible,
        surviving=surviving,
        full_anchors=full,
        full_surviving=full_surviving,
        mean_committed=sum(committed) / len(committed),
        full_mean_committed=1 + sum(full_surviving) / full if full else None,
        changed_top16_sets=changed_sets,
        changed_proposals=changed_ids,
        shorter_prefixes=lost,
        longer_prefixes=gained,
        selector_vs_unary=unary_changed,
        target_scaling_changes=scaled_changed,
        committed_by_anchor=committed,
        nonoverlap_commits=rounds,
        unscored_tail=stored - cursor,
    )
