import json, hashlib, sys, os, time, resource
from pathlib import Path
from collections import Counter, defaultdict

if not __debug__:
    raise RuntimeError("checks require assertions")
D = Path(__file__).resolve().parent
S = D.parent / "screen-audit"
sys.path.insert(0, str(S))
import audit as A
from audit import BANK, digest, bank, overlap, protection, isolation, sources, sha256_file

R = S / "provisional-v1"
assert (
    sha256_file(R / "report.json")
    == "b20ee79ed3456279131a08b93c3ae3fb8676859ac4e2cee1ba8e57f67bebc24e"
)
rep = json.loads((R / "report.json").read_bytes())
assert sha256_file(S / "audit.py") == rep["code"]
assert os.environ["PYTHONHASHSEED"] == "0"
for line in (S / "dependencies.sha256").read_text().splitlines():
    pin, name = line.split()
    assert sha256_file(Path(name)) == pin
TER = "nemotron-terminal"
PRE = "1d7a49f7cbb0eaaea01c9c3fb16757c40c028c6a2d65f4a3bf205e92d0e406a6"
TASK = "Task Description:"
STATE = "Current terminal state:"
TRIO = {"embedded", "near", "word_span"}


def label(r):
    return "cal:" + digest(r["id"])[:16]


def write(name, data):
    if (D / name).exists():
        assert json.loads((D / name).read_bytes()) == json.loads(json.dumps(data)), name
        status("verified", name)
        return
    with (D / name).open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def status(*args):
    print(
        time.strftime("%H:%M:%S"),
        *args,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "MiB",
        flush=True,
    )


def classify(r):
    s = r["source"]
    if s != TER:
        return s
    p = sources.TRAINING_FILES[s][r["source_sha256"]]
    return "terminal-" + ("synthetic" if p.startswith("synthetic_tasks/") else Path(p).stem)


def parse(r):
    m = r["messages"]
    if (
        len(m) < 3
        or len(m) % 2 != 1
        or r["tools"]
        or r.get("source_tools")
        or any(
            set(x) != {"role", "content"}
            or x["role"] != ("assistant" if i % 2 else "user")
            or not isinstance(x["content"], str)
            or not x["content"].strip()
            for i, x in enumerate(m)
        )
    ):
        return
    u = m[0]["content"]
    if u.count(TASK) != 1 or u.count(STATE) != 1:
        return
    pre, _, rest = u.partition(TASK)
    if digest(pre) != PRE:
        return
    task, sep, state = rest.partition(STATE)
    if sep and task.strip() and state.strip():
        return pre + TASK, task, state, [x["content"] for x in m[1:]]


def qstream():
    sha = hashlib.sha256()
    counts = Counter()
    for line in (R / "quarantine.jsonl").open("rb"):
        sha.update(line)
        q = json.loads(line)
        counts[q["role"]] += 1
        if q["role"] == "train":
            yield q
    assert sha.hexdigest() == rep["quarantine_sha256"] and counts == {
        "cal": 20,
        "train": 143003,
        "draw": 1544,
    }


def init():
    for name in ("calibration.jsonl", "protection.json", "result.json"):
        assert sha256_file(BANK / name) == rep["bank"][name]
    cal = [json.loads(l) for l in (BANK / "calibration.jsonl").open()]
    g, meta = A.load()
    assert meta["pins"] == rep["pins"] and meta["coverage"] == rep["coverage"]
    stats = Counter()
    for r in cal:
        f, _ = g.check(r, True)
        stats.update(f)
        stats["rows"] += 1
        stats["rejected"] += bool(f)
    assert stats == rep["audit"]["cal"]
    g.ids.update(
        k
        for n in json.loads((BANK / "protection.json").read_bytes())["identities"]
        for k in overlap.aliases(n)
    )
    return cal, g


def hits(g, t):
    owners = defaultdict(set)
    for owner, why in g.index.matches({"text": t}).items():
        owners[owner].update(why)
    norm = overlap.normalize(t)
    if norm in g.index.docs:
        for owner in g.index.owners[g.index.docs[norm]]:
            owners[owner].add("exact")
    tok = A.words(t)
    if tuple(tok) in g.templates:
        owners[g.templates[tuple(tok)]].add("template")
    for key in A.windows(tok, 16):
        if key in g.runs:
            owners[g.runs[key]].add("word_span")
            break
    return owners


def census(cal, g):
    ct = {label(r) for r in cal if r["source"] == TER}
    ca = {label(r) for r in cal if r["category"] == "agentic"}
    assert len(ct) == 6 and len(ca) == 8
    pref = next(parse(r)[0] for r in cal if r["source"] == TER)
    prehits = hits(g, pref)
    print(
        "prefix-only",
        len(prehits),
        set(prehits) == ct,
        Counter(w for v in prehits.values() for w in v),
    )
    stats = defaultdict(Counter)
    systems = defaultdict(Counter)
    first = {}
    trainhash = hashlib.sha256()
    qs = qstream()
    q = next(qs)
    offsets = []
    offset = 0
    with (BANK / "train.jsonl").open("rb") as f:
        for i, line in enumerate(f, 1):
            pos = offset
            offset += len(line)
            trainhash.update(line)
            if q and q["ordinal"] == i:
                curr, q = q, next(qs, None)
            else:
                curr = None
            if b'"category":"agentic"' not in line:
                continue
            r = json.loads(line)
            if r["category"] != "agentic":
                continue
            assert curr
            k = classify(r)
            c = stats[k]
            c["rows"] += 1
            c["thinking"] += int(r["thinking"])
            flags = set(curr["flags"])
            refs = set(curr["refs"])
            c.update(flags)
            c["trio_only"] += flags == TRIO
            c["trio_all"] += TRIO <= flags
            c["refs_at_cap"] += len(refs) == 8
            c["all_six_terminal_cal"] += ct <= refs
            c["only_six_terminal_cal"] += ct == refs
            c["any_eval_ref"] += any(x.startswith("eval:") for x in refs)
            c["cal_outside_agentic"] += bool({v for v in refs if v.startswith("cal:")} - ca)
            c["repo_metadata"] += bool(r.get("repo_name"))
            if r["source"] == TER:
                parts = parse(r)
                c["pinned_layout"] += bool(parts)
                c["pinned_prefix"] += r["messages"][0]["content"].startswith(pref)
                if parts:
                    systems[k][digest(parts[2])] += 1
            else:
                if r["messages"][0]["role"] == "system":
                    sysmsg = r["messages"][0]["content"]
                    sysh = digest(sysmsg)
                    systems[k][sysh] += 1
                    first.setdefault(sysh, sysmsg)
                    c["system"] += 1
            offsets.append((pos, k, flags == TRIO, refs == ct))
    assert (
        q is None
        and i == 500000
        and trainhash.hexdigest() == rep["bank"]["train.jsonl"]
        and len(offsets) == 60000
    )
    for k in stats:
        c = stats[k]
        c["distinct_state_or_system"] = len(systems[k])
        if k.startswith("terminal-"):
            states = {digest(parse(r)[2]) for r in cal if r["source"] == TER and parse(r)}
            c["exact_initial_state_in_cal"] = sum(n for h, n in systems[k].items() if h in states)
        else:
            for h, n in systems[k].items():
                text = first[h]
                owners = hits(g, text)
                for why in set().union(*owners.values()):
                    c["system_only_" + why] += n
                for src in ("cal:", "eval:"):
                    c["system_only_" + src[:-1]] += n * any(w.startswith(src) for w in owners)
                c["system_hash_in_ids"] += n * bool(isolation.identity_keys({"text": text}) & g.ids)
    write(
        "census.json",
        dict(
            counts=stats,
            cal_prefix_only_refs=len(prehits),
            prefix_only_all_six_terminal=set(prehits) == ct,
            prefix_only_flags=Counter(w for v in prehits.values() for w in v),
            report=sha256_file(R / "report.json"),
        ),
    )
    status("census complete", len(offsets))
    return offsets


if __name__ == "__main__":
    cal, g = init()
    status("index ready")
    offsets = census(cal, g)
    if "--diagnose" in sys.argv:
        import residual

        residual.run(cal, g, offsets)
