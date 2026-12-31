from census import *
from bitdraft.io import canonical_json
import re
from functools import lru_cache

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_OFFLINE="1",
    HF_HOME=str(D),
    TMPDIR=str(D),
)
sys.path[:0] = [str(D.parent / p) for p in ("official-run/deps", "writer", "screen-tokenize")]
from prompts import Official, encode, too_long
import bridge


def origin_labels(cal):
    d = defaultdict(set)
    for name in rep["pins"]:
        if name.endswith("texts.jsonl"):
            for line in (A.ART / name).open():
                d["eval:" + digest(json.loads(line)["text"])[:16]].add(
                    "public"
                    if "suite13-" in name
                    else ("recovery" if "/eval/" in name else "builder")
                )
        elif name.startswith("suite13-public/suite13-"):
            data = json.loads((A.ART / name).read_bytes())
            for row in data["tasks"]:
                for t in overlap.passages(row):
                    d["eval:" + digest(t)[:16]].add("suite_tasks")
            for row in data.get("authored_dev_dialogues", []):
                for t in ("first_user", "second_user"):
                    d["eval:" + digest(row[t])[:16]].add("dev")
    for r in cal:
        d[label(r)].add("cal_" + r["category"])
    assert len(d) == 11218 + 64
    return d


def reasons(g, t):
    return set().union(*hits(g, t).values()) if t.strip() else set()


def study_swe(g, cal, offsets):
    origins = origin_labels(cal)
    counts = defaultdict(Counter)

    @lru_cache(4096)
    def exact(t):
        n = overlap.normalize(t)
        if n not in g.index.docs:
            return set()
        return set().union(*(origins[label] for label in g.index.owners[g.index.docs[n]]))

    @lru_cache(4096)
    def text_identity(t):
        return bool(isolation.identity_keys({"text": t}) & g.ids)

    status("SWE trace")
    with (BANK / "train.jsonl").open("rb") as f:
        for pos, k, _, _ in offsets:
            if k.startswith("terminal-"):
                continue
            f.seek(pos)
            r = json.loads(f.readline())
            c = counts[k]
            c["n"] += 1
            fields = defaultdict(set)
            user = bank.user_turns(r)[0]
            issue = bank._extract_issue_body(user)
            if issue != user:
                fields["issue"].add(issue)
            else:
                c["unparsed_issue"] += 1
            for m in r["messages"]:
                role = m["role"]
                fields[role].update(overlap.fragments(m.get("content")))
                if not m.get("tool_calls"):
                    continue
                fields["call_json"].add(canonical_json(m["tool_calls"]).decode())
                for call in m["tool_calls"]:
                    for key, value in call.items():
                        if key == "function":
                            for key2, v in value.items():
                                fields["call_name" if key2 == "name" else "call_args"].update(
                                    overlap.fragments(v)
                                )
                        else:
                            fields["call_" + ("type" if key == "type" else "id")].update(
                                overlap.fragments(value)
                            )
            fields["joined"].add(bank.text_of(r))
            markers = set()
            for kind, values in fields.items():
                for t in values:
                    if not t.strip():
                        continue
                    owners = exact(t)
                    if owners:
                        markers.add("exact_" + kind)
                        markers.update("exact_origin_" + origin for origin in owners)
                        if kind in ("call_type", "call_name"):
                            markers.update(kind + "_origin_" + origin for origin in owners)
                    if text_identity(t):
                        markers.add("identity_" + kind)
            raw_names = {v for n in protection.family_identifiers(r) for v in overlap.aliases(n)}
            if raw_names & g.ids:
                markers.add("raw_family")
            if set(overlap.aliases("repository:" + r["repo_name"])) & g.ids:
                markers.add("repository")
            if overlap.identities(r) & g.ids:
                markers.add("identity_nonpassage")
            if not A.keys(r) & g.ids:
                raise ValueError("identity not reproduced")
            if "identity_call_type" in markers and "exact_call_type" in markers:
                c["call_type_sufficient_both"] += 1
            if not any(s.startswith("exact_") for s in markers):
                c["exact_unresolved"] += 1
            if not any(s.startswith("identity_") for s in markers):
                c["identity_unresolved"] += 1
            c.update(markers)
            if issue != user:
                why = reasons(g, issue)
                c["issue_any"] += bool(why)
                c.update("issue_" + w for w in why)
            if c["n"] <= 250:
                c["sample"] += 1
                for name, vals in [
                    ("user", fields["user"]),
                    ("history", fields["tool"] | fields["assistant"] | fields["call_args"]),
                    ("calls", fields["call_json"]),
                ]:
                    why = set().union(*(reasons(g, t) for t in vals))
                    c["sample_" + name + "_any"] += bool(why)
                    c.update("sample_" + name + "_" + w for w in why)
            if c["n"] % 3000 == 0:
                status(k, c["n"])
    write("swe.json", counts)
    status("SWE complete")


def segments(r):
    pre, task, state, hist = parse(r)
    original = r["messages"][0]["content"]
    assert original == pre + task + STATE + state
    first = original[len(pre) :]
    d = {
        "task": {task.strip()},
        "first": {first},
        "history": set(hist),
        "joined": {"\n".join([first, *hist])},
        "history_joined": {"\n".join(hist)},
        "comparison": bank.comparison_texts(r),
        "state": {state},
    }
    d["unchanged"] = A.contents(r) - {original, bank.text_of(r)}
    assert d["unchanged"] >= set(hist)
    return d


def crossed(g, prefix, task):
    for tokenize, table, width in [
        (A.words, g.runs, 16),
        (lambda t: protection.code_tokens(overlap.normalize(t)), g.index.postings, 5),
        (lambda t: protection.code_tokens(overlap.normalize(t)), g.index.postings, 13),
    ]:
        before = tokenize(prefix)[1 - width :]
        after = tokenize(task[:512])[: width - 1]
        if any(z in table for z in A.windows(before + after, width)):
            return True
    return False


def related(r):
    out = set()
    for t in bank.comparison_texts(r):
        tokens = A.words(t)
        if len(tokens) >= 4:
            out.add(hash(tuple(tokens)))
        out.update(A.windows(tokens, 24))
    return out


def run(cal, g, offsets):
    bridge.pins()
    study_swe(g, cal, offsets)
    from terminal import study_terminal

    study_terminal(cal, g, offsets)
