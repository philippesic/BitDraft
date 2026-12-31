import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from chunks import prefill
from run import check, command, headroom, here, keys, load, rec


def counters(folder, key):
    data = (folder / f"{key}.metrics").read_text()
    return {
        k: int(float(v))
        for k, v in re.findall(r'^llamacpp:(\S+_total(?:\{position="\d+"\})?) (\S+)$', data, re.M)
    }


def analyze(folder, lib, ref, prior, mode=""):
    arm = folder.name
    d = int(arm[0])
    trace = "t" in arm
    exact = "e" in arm
    args = load(folder / "argv.json")
    params = (lib, int(args[args.index("--port") + 1]), d, exact, trace)
    assert args == (prefill(*params, mode) if mode else command(*params))
    assert load(folder / "release.json") == dict(reaped=True, returncode=0)
    maps = (folder / "library-maps.txt").read_text()
    libs = {
        Path(l.split()[-1]) for l in maps.splitlines() if re.search("/lib(ggml|llama|mtmd).*so", l)
    }
    assert all(p.parent == lib for p in libs)
    assert {p.name.split(".so")[0] for p in libs} >= {
        "libggml-cuda",
        "libllama",
        "libggml-base",
        "libggml-cpu",
        "libllama-server-impl",
    }
    assert ("/witness.so" in maps) == trace
    log = (folder / "server.log").read_text()
    assert "offloaded 53/53 layers to GPU" in log
    assert "CPU_Mapped model buffer size =  1362.69 MiB" in log
    assert "CUDA0 model buffer size = 14225.73 MiB" in log
    assert "bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off dc_w1ax=0" in log
    assert "n_ctx_slot = 512" in log
    assert ("created context checkpoint" in log) == ("c" not in mode)
    size = 192 if "w" in mode else 64
    assert list(map(int, re.findall(r"llama_context: n_ubatch + = (\d+)", log))) == (
        [size, 64] if d else [size]
    )
    assert ("live_exact width=" in log) == exact
    if exact:
        dispatches = {
            int(w): (int(b), int(r), int(h))
            for w, b, r, h in re.findall(
                r"live_exact width=(\d+) body=(\d+) raw=(\d+) head=(\d+)", log
            )
        }
        assert set(dispatches) <= {5, 6} and 6 in dispatches
        assert all(b == 416 * h and h > 0 for b, r, h in dispatches.values())
        assert dispatches[6][1] > 0

    if d:
        assert "offloaded 6/6 layers to GPU" in log
        assert "CPU_Mapped model buffer size =   197.31 MiB" in log
        assert "CUDA0 model buffer size =   757.41 MiB" in log
        for key in ["logit_scale", "final_logit_softcapping"]:
            assert re.search(r"dflash\." + key + r" f32 += 0\.000000", log)
    assert not re.search("out of memory|CUDA error|failed to allocate", log, re.I)
    summary = next(s for s in log.splitlines() if s.startswith("bitdraft_dc_summary"))
    assert re.search(r"fusion_off=[1-9]", summary)
    assert ("nvfp4_dc width=6 " in log) == (exact and d == 5)
    assert ("DFlash W1A8 v2 admitted" in log) == bool(d)
    assert ("adding speculative implementation 'draft-dflash2'" in log) == bool(d)
    assert ("BITDRAFT_PACK_W1 summary" in log) == bool(d)
    if d:
        assert f"n_max={d}," in log and "DFlash target features via device buffer" in log
        assert re.search(r"pack_tiled=[1-9]\d* max_n=" + str(d + 1) + r"\b", log)
    if trace:
        heads = re.findall(
            r"live_graph (\w+) output.weight nvfp4 CUDA0 w=(0x\w+) scale=(0x\w+) width=(\d+)", log
        )
        assert heads and {r for r, *_ in heads} == ({"target", "draft"} if d else {"target"}), (
            heads[:4]
        )
        pointers = {(w, s) for _, w, s, _ in heads}
        assert len(pointers) == 1
        cuda = re.findall(r"live_cuda_head width=(\d+) w=(0x\w+) scale=(0x\w+)", log)
        assert {(w, s) for _, w, s in cuda} == pointers
        tables = re.findall(r"live_graph (\w+) token_embd.weight q8_0 CPU_Mapped w=(0x\w+)", log)
        assert {role for role, _ in tables} == ({"draft", "target"} if d else {"target"})
        assert len({addr for _, addr in tables}) == 1
        if d:
            assert all(
                re.search("selector_" + key + r".weight \w+ CPU_Mapped", log)
                for key in ["predecessor", "successor"]
            )
            assert re.search(r"fc.weight q4_K CUDA0", log)
            assert any(r == "draft" and int(n) == d + 1 for r, _, _, n in heads)
        paths = re.findall(
            r"NVFP4 path=(\w+) cols=(\d+) groups=1 calls=(\d+) scalar=(\d+) args=\d+ device=(\d+)",
            log,
        )
        assert paths and all(n == s == g for p, w, n, s, g in paths)
        if not exact:
            assert any(p == "mmvq" and int(w) == d + 1 for p, w, *_ in paths)
        if d == 5 and exact:
            assert not [w for _, w, *_ in paths if 5 <= int(w) <= 6]
    logs = [(int(p), int(a)) for a, p in re.findall(r"(\d+) accepted /\s*(\d+) generated", log)]
    pid = load(folder / "server-owner.json")["pid"]
    prev = counters(folder, "init")
    rows = {}
    pairs = []
    gpu = []
    for key in keys:
        row = load(folder / f"{key}.json")
        counts = check(row, key, d, ref)
        response = row["response"]
        curr = counters(folder, key)
        delta = {k: v - prev.get(k, 0) for k, v in curr.items()}
        prev = curr
        gpu.append(
            next(
                int(m)
                for p, m in re.findall(r"(\d+),\s*(\d+)", (folder / f"{key}.gpu").read_text())
                if int(p) == pid
            )
        )
        assert not any(
            curr[k]
            for k in [
                "kv_preemptions_total",
                "kv_preempted_tokens_total",
                "prompt_tokens_cached_total",
            ]
        )
        assert delta["prompt_tokens_total"] == len(row["ids"])
        tokens = len(response["tokens"])
        assert delta["tokens_predicted_total"] == tokens
        assert tokens == (32 if key == "warm" else 160)
        prop, acc = counts["proposed"], counts["accepted"]
        steps = delta["spec_decode_num_drafts_total"]
        assert delta["spec_decode_num_draft_tokens_total"] == prop
        assert delta["spec_decode_num_accepted_tokens_total"] == acc
        pos = [
            delta['spec_decode_num_accepted_tokens_per_pos_total{position="' + str(i) + '"}']
            for i in range(d)
        ]
        assert sum(pos) == acc and steps <= prop <= steps * max(d, 1)
        if d:
            pairs.append((prop, acc))
            assert pos == sorted(pos, reverse=True) and pos[0] <= steps
        sig = (prop, acc, steps, pos)
        assert prior.setdefault((d, key), sig) == sig, (key, sig, prior[(d, key)])
        if key == "warm":
            continue
        rows[key] = dict(
            tokens=tokens,
            wall=row["wall"],
            proposed=prop,
            accepted=acc,
            rounds=steps,
            positions=pos,
        )
    assert logs == pairs, (logs, pairs)
    totals = {
        k: sum(row[k] for row in rows.values())
        for k in ["tokens", "wall", "proposed", "accepted", "rounds"]
    }
    totals["positions"] = [sum(t) for t in zip(*(row["positions"] for row in rows.values()))]
    totals["tps"] = totals["tokens"] / totals["wall"]
    totals["min_free"] = headroom(folder)
    totals["process_mib"] = gpu
    print(folder, totals, flush=True)
    return dict(rows=rows, totals=totals, dc=summary, libraries=sorted(map(str, libs)))


def external(ref):
    refs = here.parent / "nvfp4-exact"
    manifest = (refs / "refs.sha256").read_text()
    for key in keys[1:]:
        path = refs / "refs" / key
        assert hashlib.sha256(path.read_bytes()).hexdigest() + "  refs/" + key in manifest
        logits = np.memmap(path, dtype="<f4", mode="r", shape=(160, 202048))
        ids = load(ref / f"{key}.json")["response"]["tokens"]
        diff = np.flatnonzero(logits.argmax(axis=1) != ids)
        print("historical serial", key, len(diff), "differences, first", diff[:1])


if __name__ == "__main__":
    ref = here / sys.argv[1] / "0t"
    prior = {}
    results = {}
    external(ref)
    for job in sys.argv[1:]:
        lib = rec / "integrated/build/bin" if job == sys.argv[1] else here / "build/bin"
        results[job] = {}
        if (here / job / "wc").is_dir():
            for mode in ["c", "w", "wc"]:
                other = here / job / mode / "0t"
                print("External comparison", mode)
                external(other)
                results[job][mode] = {}
                for folder in sorted(other.parent.iterdir()):
                    results[job][mode][folder.name] = analyze(folder, lib, other, {}, mode)
            continue
        for folder in sorted((here / job).iterdir()):
            if folder.is_dir():
                results[job][folder.name] = analyze(folder, lib, ref, prior)
    print("AUDIT_OK")
    print(json.dumps(results, indent=2))
