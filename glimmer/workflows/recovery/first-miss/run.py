import ast, datetime as dt, json, os, re, struct, subprocess, sys, time
from pathlib import Path
from zoneinfo import ZoneInfo

D = Path(__file__).resolve().parent
R = D.parent
PREV = R / "raw-head-live/rawlive01"
sys.path.insert(0, str(R / "raw-head-live"))
import live

b = live.b
STEPS = ["liveq", "livew", "q", "w", "codes", "float", "clip"]
VARIANTS = {"codes", "float", "clip"}
REC = struct.Struct("<104iQ")
assert __debug__


def guard(seconds=45):
    result = subprocess.check_output(
        ["timeout", "8", "python3", R / "astra_remaining.py"], text=True
    )
    now = dt.datetime.now(ZoneInfo("America/Los_Angeles"))
    print(now.isoformat(), result.strip(), flush=True)
    assert ast.literal_eval(result)["primary"] >= 10, "HANDOFF"
    assert now + dt.timedelta(seconds=seconds) < now.replace(hour=4, minute=35, second=0)


def base(name):
    return "03-matched" if name in ("liveq", "q") else "05-raw4"


def unary(folder):
    return folder.parent.name.startswith("unary")


def argv(folder, port):
    tag = folder.name
    args = live.argv(base(tag)[3:], port)
    old = b.read(PREV / base(tag) / "argv.json")
    old[old.index("--port") + 1] = str(port)
    assert old == args
    extras = [
        "LD_LIBRARY_PATH=" + str(D) + ":" + str(b.LIB),
        "FM_FILE=" + str(folder / "stream.bin"),
    ]
    if unary(folder):
        extras[0] = "LD_LIBRARY_PATH=" + str(D / "unary") + ":" + str(b.LIB)
        extras += ["FM_UNARY=" + str(folder / "unary.bin")]
    if folder.parent.name != "miss01":
        extras += ["FM_SCORES=" + str(folder / "scores.bin")]
    if not tag.startswith("live"):
        extras += ["FM_DENSE=1"]
    if tag in VARIANTS:
        extras += ["LD_PRELOAD=" + str(D / "act.so"), "FM_ACT=" + tag]
    args[1:1] = extras
    return args + ["-t", "4", "-tb", "4", "-td", "4", "-tbd", "4", "--threads-http", "2"]


def parse(raw, ids, gold, dense):
    index = proposed = accepted = 0
    output = {}
    for rec in REC.iter_unpack(raw):
        pos, token, left, mode, d = rec[:5]
        assert (pos, token, left, mode, d) == (
            len(ids) + index,
            gold[index],
            len(gold) - index - 2,
            int(dense),
            6656,
        ), (rec[:5], len(ids), index, len(gold))
        assert left > 0
        pred = 0
        candidates = []
        choices = []
        draft = []
        for j in range(5, 104, 33):
            tokens, walk = rec[j + 1 : j + 17], rec[j + 17 : j + 33]
            assert len(set(tokens)) == 16 and min(walk) >= 0 and max(walk) < 16
            pred = walk[pred]
            assert tokens[pred] == rec[j]
            draft.append(rec[j])
            candidates.append(tokens)
            choices.append(walk)
        labels = gold[index + 1 : index + 4]
        n = min(3, left)
        p = next((i for i in range(n) if labels[i] != draft[i]), n)
        output[index] = (labels, candidates, choices, draft, rec[-1])
        index += 1 if dense else p + 1
        if not dense:
            proposed += n
            accepted += p
    assert index in (len(gold) - 2, len(gold) - 1) and (not dense or index == len(gold) - 2)
    return output, (proposed, accepted)


def verify(folder, key, row, raw):
    tag = folder.name
    ref = b.read(PREV / base(tag) / (key + ".json"))
    tgt = b.read(PREV / "01-target" / (key + ".json"))
    r = row["response"]
    assert row["ids"] == tgt["ids"] == ref["ids"]
    for field in live.FIELDS:
        assert r[field] == tgt["response"][field] == ref["response"][field]
    assert not r["truncated"] and r["stop_type"] == "limit" and r["timings"]["cache_n"] == 0
    assert len(row["ids"]) == r["tokens_evaluated"] == r["timings"]["prompt_n"]
    assert len(r["tokens"]) == r["tokens_predicted"] == (32 if key == "warm" else 160)
    b.verify_generation(r, b.completion_payload(row["ids"], len(r["tokens"]), 8101), True)
    dense = not tag.startswith("live")
    records, pair = parse(raw, row["ids"], r["tokens"], dense)
    counts = b.native_counts(r, True)
    assert pair == (counts["proposed"], counts["accepted"]), (pair, counts)
    if not dense:
        assert counts == b.native_counts(ref["response"], True)
    return records


def canonical(data):
    for rec in REC.iter_unpack(data):
        prev = range(16)
        out = list(rec[:5])
        for j in range(5, 104, 33):
            ids = rec[j + 1 : j + 17]
            out.append((rec[j], sorted(ids), [ids[rec[j + 17 + p]] for p in prev]))
            prev = sorted(range(16), key=ids.__getitem__)
        yield (*out, rec[-1])


def match(data, other):
    assert len(data) == len(other)
    for i, (x, y) in enumerate(zip(canonical(data), canonical(other), strict=True)):
        assert x == y, (i, x[-1], y[-1], x[:-1] == y[:-1])


def audit(folder):
    tag = folder.name
    args = b.read(folder / "argv.json")
    assert args == argv(folder, int(args[args.index("--port") + 1]))
    assert b.read(folder / "release.json") == {"returncode": 0, "reaped": True}
    maps = (folder / "library-maps.txt").read_text()
    libs = {
        Path(x.split()[-1]) for x in maps.splitlines() if re.search(r"/lib(ggml|llama).*\.so", x)
    }
    changed = (
        {D / "unary/libllama-common.so.1", D / "unary/libllama.so.1"}
        if unary(folder)
        else {D / "libllama-common.so.1"}
    )
    assert changed == {p for p in libs if p.parent != b.LIB}
    assert (str(D / "act.so") in maps) == (tag in VARIANTS)
    log = (folder / "server.log").read_text()
    for phrase in [
        "fusion=off dc_w1ax=0",
        "n_max=3, n_min=0, p_min=0.00",
        "draft-dflash2",
        "n_threads = 4",
        "DFlash target features via device buffer",
        "bitdraft_dc_summary limit=32 split_kv_cap=8",
        "dc_tile width=4 tile=4",
        args[args.index("-md") + 1],
        args[args.index("-m") + 1],
    ]:
        assert phrase in log, phrase
    if tag in VARIANTS:
        arms = re.findall(r"FM_DOT mode=(\w+) w=(\S+) k=(\d+) m=(\d+) n=4", log)
        assert len(arms) == 15 and len(set(arms)) == 15 and all(a[0] == tag for a in arms), arms
        assert "BITDRAFT_PACK_W1 summary" not in log
    else:
        assert "FM_DOT" not in log
        assert ("BITDRAFT_PACK_W1 summary" in log) == (base(tag) == "05-raw4")
        if base(tag) == "05-raw4":
            assert b.check_trace(log, 0, 2)["max_n"] == 4
    data = (folder / "stream.bin").read_bytes()
    if unary(folder):
        match(data, (D / "miss02" / tag / "stream.bin").read_bytes())
        assert (folder / "unary.bin").stat().st_size == len(data) // REC.size * 192
    if tag == "codes":
        match(data, (folder.parent / "w/stream.bin").read_bytes())
    results = {}
    for key in b.KEYS:
        row = b.read(folder / (key + ".json"))
        n = row["trace_bytes"]
        results[key] = verify(folder, key, row, data[:n])
        data = data[n:]
    assert not data
    print("verified", tag, sum(map(len, results.values())), flush=True)
    return results


def launch(folder, step):
    guard()
    tag = folder.name
    folder.mkdir()
    port = b.port_number()
    args = argv(folder, port)
    live.save(folder / "argv.json", args)
    offset = 0
    with b.launch_server(args, b.LIB, folder / "server.log", port, startup_timeout=32):
        for i, key in enumerate(b.KEYS, 1):
            ids = b.read(PREV / "01-target" / (key + ".json"))["ids"]
            start = time.monotonic()
            r = b.request(
                port,
                "completion",
                b.completion_payload(ids, 32 if key == "warm" else 160, 8101),
                timeout=36,
            )
            raw = (folder / "stream.bin").read_bytes()[offset:]
            row = dict(response=r, ids=ids, trace_bytes=len(raw))
            live.save(folder / (key + ".json"), row)
            records = verify(folder, key, row, raw)
            if unary(folder):
                match(
                    raw,
                    (D / "miss02" / tag / "stream.bin").read_bytes()[offset : offset + len(raw)],
                )
            if tag == "codes":
                match(
                    raw, (folder.parent / "w/stream.bin").read_bytes()[offset : offset + len(raw)]
                )
            offset += len(raw)
            print(
                f"step={step + i}",
                tag,
                key,
                "anchors",
                len(records),
                "seconds",
                round(time.monotonic() - start, 3),
                flush=True,
            )
    audit(folder)
    scope = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[
        1
    ].lstrip("/")
    print("peak", (scope / "memory.peak").read_text().strip(), flush=True)


def main():
    action, name, *tags = sys.argv[1:]
    assert re.fullmatch("(miss|unary)[0-9]+", name)
    out = D / name
    if action == "run":
        guard(int(os.environ["FM_CAP"]) + 8)
        assert len(os.sched_getaffinity(0)) <= 4
        scope = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[
            1
        ].lstrip("/")
        assert (
            int((scope / "memory.max").read_text()) <= 14 << 30
            and int((scope / "memory.swap.max").read_text()) == 0
        )
        out.mkdir(exist_ok=True)
        for i, tag in enumerate(tags):
            assert tag in STEPS
            launch(out / tag, 6 * i)
    else:
        assert action == "audit"
        for tag in tags:
            audit(out / tag)
    print("FIRST_MISS_PASS", flush=True)


if __name__ == "__main__":
    main()
