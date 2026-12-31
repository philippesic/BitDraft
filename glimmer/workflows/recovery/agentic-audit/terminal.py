from residual import *
from bitdraft.data.writer import stream_aliases


def protect_token_keys(cal, g, tok):
    for r in cal:
        txt = tok.render(
            r["messages"], r["tools"], reasoning_effort="high" if r["thinking"] else "low"
        )
        keys = protection.source_names(r, txt) | {
            protection.canonical_identity({"tokens": list(tok.tokenize(txt))}),
            r["prompt_sha256"],
        }
        g.ids.update(k for n in keys for k in overlap.aliases(n))
    assert "heldout24" in g.ids


def inspect_text(g, t):
    flags = reasons(g, t)
    if isolation.identity_keys({"text": t}) & g.ids:
        flags.add("protected_identity")
    return flags


def components(g, r):
    cache = {}
    for name, ts in segments(r).items():
        flags = set()
        for t in ts:
            if t not in cache:
                cache[t] = inspect_text(g, t)
            flags.update(cache[t])
        yield name, flags


def study_terminal(cal, g, offsets):
    status("terminal start")
    tok = Official()
    spec = json.loads(A.SPEC.read_bytes())
    protect_token_keys(cal, g, tok)
    states = set()
    for r in cal:
        if r["source"] != TER:
            continue
        seg = segments(r)
        states.update(seg["state"])
        for tag in ("task", "first", "joined", "history_joined"):
            for t in seg[tag]:
                g.add(t, label(r))
                g.ids.update(isolation.identity_keys({"text": t}))
    sg = A.Guard(set(), states)

    @lru_cache(8192)
    def state_check(t):
        return reasons(sg, t)

    stats = defaultdict(Counter)
    screen = R / "screen.jsonl"
    assert sha256_file(screen) == rep["outputs"]["screen"]["sha256"]
    families = set()
    spans = set()
    ids = {}
    seen = set()
    for line in screen.open("rb"):
        raw = json.loads(line)
        families.update(overlap.identities(raw))
        families.update(protection.source_names(raw))
        spans.update(related(raw))
    status("screen comparison ready")
    full = 0
    with (BANK / "train.jsonl").open("rb") as f:
        for pos, k, trio, six in offsets:
            if not k.startswith("terminal-"):
                continue
            f.seek(pos)
            r = json.loads(f.readline())
            c = stats[k]
            c["all"] += 1
            prefix, task, state, hist = parse(r)
            s = state_check(state)
            c.update("detached_state_" + w for w in s)
            c["detached_state_any"] += bool(s)
            edge = crossed(g, prefix, task)
            c["boundary"] += edge
            c["trio_six"] += trio and six
            c["trio_six_noedge"] += trio and six and not edge
            c["trio_six_noedge_different_state"] += trio and six and not edge and "exact" not in s
            narrow = (
                k == "terminal-synthetic"
                and trio
                and six
                and not edge
                and "exact" not in s
                and not r.get("repo_name")
                and not r.get("split")
            )
            sample = c["all"] <= 500
            if not (narrow or sample):
                continue
            full += 1
            measures = dict(components(g, r))
            residual = set().union(*measures.values())
            for prefixkey, active in [("sample_", sample), ("narrow_", narrow)]:
                if not active:
                    continue
                c[prefixkey + "n"] += 1
                for name, flags in measures.items():
                    c[prefixkey + name] += bool(flags)
                c[prefixkey + "residual"] += bool(residual)
                c.update(prefixkey + "residual_" + w for w in residual)
                c[prefixkey + "detached_state_or_residual"] += bool(s or residual)
            if full % 500 == 0:
                status(
                    "residual checks",
                    full,
                    stats["terminal-synthetic"]["compatible_plain"],
                    stats["terminal-synthetic"]["compatible_thinking"],
                )
            if not narrow or residual:
                continue
            mode = "thinking" if r["thinking"] else "plain"
            c["no_other_match_" + mode] += 1
            assert A.keys(r).isdisjoint(g.ids) and not protection.has_heldout_record_identity(r)
            try:
                row, keys = encode(r, tok, spec)
            except (ValueError, TypeError, KeyError):
                c["encoding_error_" + mode] += 1
                continue
            if too_long(row, spec):
                c["length_" + mode] += 1
                continue
            if not keys.isdisjoint(g.ids):
                c["identity_" + mode] += 1
                continue
            group = overlap.identities(row) | keys
            runs = related(row)
            if not families.isdisjoint(group) or not spans.isdisjoint(runs):
                c["related_" + mode] += 1
                continue
            try:
                protection.admit_same_purpose_identities(
                    row | dict(aliases=stream_aliases(row)),
                    row["token_sha256"],
                    ids,
                    seen,
                    g.ids,
                    include_messages=True,
                )
            except ValueError:
                c["alias_conflict_" + mode] += 1
                continue
            families.update(group)
            spans.update(runs)
            c["compatible_" + mode] += 1
            c["compatible_strict_state_" + mode] += not s
    write("terminal.json", stats)
    status("terminal complete", full)
