from residual import *
import itertools, string


def tokens(t):
    return protection.code_tokens(overlap.normalize(t))


def shared(t, width=24):
    return overlap.grams(tokens(t), width)


def block_lines():
    p = BANK / "train.jsonl"
    size = p.stat().st_size
    assert size == 4302981814
    with p.open("rb") as f:
        for j in range(40):
            f.seek((2 * j + 1) * size // 80)
            f.readline()
            for _ in range(150):
                yield f.readline()


def stage_samples(cal, g):
    guard = A.Guard(set(), set())
    cov = defaultdict(Counter)
    calset = {label(r) for r in cal if r["source"] == TER}
    for r in cal:
        if r["source"] != TER:
            continue
        for t in A.contents(r):
            guard.add(t, label(r))
        sh = defaultdict(set)
        for i, m in enumerate(r["messages"]):
            if i == 0:
                continue
            sh[m["role"]].update(shared(m["content"]))
        for role, val in sh.items():
            cov[role].update(val)
    stats = defaultdict(Counter)
    samplehash = hashlib.sha256()
    for line in block_lines():
        samplehash.update(line)
        if b'"category":"agentic"' not in line:
            continue
        r = json.loads(line)
        if r["source"] != TER:
            continue
        k = classify(r)
        c = stats[k]
        c["n"] += 1
        assert r["prompt_sha256"] == protection.canonical_identity(
            {k: r[k] for k in ("messages", "tools", "thinking", "convention")}
        )
        p, task, state, hist = parse(r)
        group = defaultdict(set)
        for j, t in enumerate(hist):
            role = "assistant" if j % 2 == 0 else "user"
            group[role].update(shared(t))
        for role, grams in group.items():
            common = cov[role]
            c[role + "_24_shared_with_any_terminal_cal_same_role"] += any(
                h in common for h in grams
            )
            c[role + "_24_shared_with_five_terminal_cal_same_role"] += any(
                common[h] >= 5 for h in grams
            )
        comp = bank.comparison_texts(r)
        assert all(not t.startswith(p) for t in comp)
        comp_hits = set().union(*(reasons(guard, t) for t in comp))
        c["comparison_any_terminal_cal"] += bool(comp_hits)
        c.update("comparison_terminal_cal_" + w for w in comp_hits)
        if c["n"] <= 64:
            c["detail_n"] += 1
            for kind, parts in [
                ("task", [task]),
                ("state", [state]),
                ("history", hist),
                ("comparison", comp),
                ("first_untouched", [r["messages"][0]["content"]]),
            ]:
                matches = set().union(*(set(hits(g, t)) for t in parts))
                c[kind + "_any"] += bool(matches)
                c[kind + "_eval"] += any(s.startswith("eval:") for s in matches)
                c[kind + "_terminal_cal"] += bool(matches & calset)
                c[kind + "_other_cal"] += bool(
                    {v for v in matches if v.startswith("cal:")} - calset
                )
    write(
        "blocks.json",
        dict(
            counts=stats,
            blocks=40,
            rows_per_block=150,
            sample_sha256=samplehash.hexdigest(),
            cal_history_24={k: sum(v >= 5 for v in ct.values()) for k, ct in cov.items()},
        ),
    )
    status("distributed sample done")


def abc(n):
    return "".join(chr(97 + ((n // (26**j)) % 26)) for j in range(5))


def field(i, j, n=32):
    return " ".join("zz" + abc(i * 300 + j * 50 + k) for k in range(n))


def synthetic(cal, g):
    controls = Counter()
    prefix = next(parse(r)[0] for r in cal if r["source"] == TER)
    owners = hits(g, prefix)
    assert set(owners) == {label(r) for r in cal if r["source"] == TER}
    base = set(g.seen)
    for common in (False, True):
        spans = set()
        keys = set()
        g.seen = set(base)
        for i in range(1200 if not common else 24):
            task, state, reply, output = (field(i, j) for j in range(4))
            messages = [
                dict(role="user", content=(prefix if common else "") + task + "\n" + state),
                dict(role="assistant", content=reply),
                dict(role="user", content=output),
            ]
            r = sources.candidate(
                "synthetic-fixture",
                abc(i),
                abc(i),
                "agentic",
                "terminal_turn",
                messages,
                source_license="fixture",
            )
            r.update(
                aliases=[],
                role="train",
                source_sha256=digest("fixture"),
                repository="synthetic-fixture",
                ancestry="verified",
                thinking=i % 5 == 0,
                convention="native",
            )
            r["prompt_sha256"] = protection.canonical_identity(
                {k: r[k] for k in ("messages", "tools", "thinking", "convention")}
            )
            flags, refs = g.check(r)
            if common:
                assert set(refs) == set(owners) and "near" in flags and "word_span" in flags
                controls["shared_instruction_rejected"] += bool(flags)
                controls.update("shared_instruction_" + w for w in flags)
            else:
                assert not flags
                controls["independent_thinking" if r["thinking"] else "independent_plain"] += 1
                fam = overlap.identities(r)
                rs = related(r)
                assert fam.isdisjoint(keys) and rs.isdisjoint(spans)
                spans.update(rs)
                keys.update(fam)
    write("controlled.json", controls)


if __name__ == "__main__":
    cal, g = init()
    status("pinned controls ready")
    stage_samples(cal, g)
    synthetic(cal, g)
    status("controls complete")
