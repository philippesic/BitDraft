import hashlib
import json
import re
import sys
from pathlib import Path

import live
import audit
import run

out = live.root / sys.argv[1]
ref = out / "0t"
historical = live.here / "nvl03/wc"
audit.prefill = live.debug
results = {}
proposals = {}
for arm, model in live.models.items():
    run.draft = model
    folder = out / arm
    prior = {}
    results[arm] = audit.analyze(folder, live.here / "build/bin", ref, prior, "wc")
    log = (folder / "server.log").read_text()
    mapped = {Path(line.split()[-1]) for line in (folder / "library-maps.txt").read_text().splitlines() if ".gguf" in line}
    assert mapped == ({run.target, model} if model else {run.target})
    assert "verbosity = 5 " in log
    assert results[arm]["totals"]["min_free"] >= (112 if model else 960)
    widths = re.findall(r"NVFP4 path=mmq cols=(\d+) groups=1 calls=411 scalar=411 args=411 device=411", log)
    assert sorted(map(int,widths)) == sorted(len(run.load(folder / f"{k}.json")["ids"]) for k in run.keys)
    assert ("synthetic-only-frozen-sign-v1" in log) == (model == live.updated)
    for key in run.keys:
        old = run.load(historical / ("3t" if model else "0t") / f"{key}.json")
        counts = run.check(old, key, 3 if model else 0, ref)
        if model != live.updated:
            assert counts == run.check(run.load(folder / f"{key}.json"),key,3 if model else 0,ref)
    if not model:
        assert "draft candidate" not in log
        continue
    assert f"loading draft model '{model}'" in log
    w1 = re.search(r"BITDRAFT_PACK_W1 summary .*down_narrow=([1-9]\d*) .*pack_tiled=([1-9]\d*) max_n=4",log)
    assert w1
    results[arm]["dispatch"] = dict(zip(["down_narrow","pack_tiled"],map(int,w1.groups())))
    clips = dict(re.findall(r"(blk\.\d+\.ffn_\w+\.w1ax\.clip) f32 += ([0-9.]+)",log))
    assert len(clips) == 15
    results[arm]["loaded_clips"] = clips
    if model == live.updated:
        export = model.parent / "export.json"
        assert hashlib.sha256(export.read_bytes()).hexdigest() == "08a3c15928ace5edb949a396dc3d227278b744b7c7edb4a8b2c8cb3eff4a23c1"
        meta = run.load(export)
        assert clips == {k:f"{v:.6f}" for k,v in meta["clips"].items()}
        assert all(results["3t"]["loaded_clips"][k] != v for k,v in clips.items())
        assert meta["metadata"]["dflash.w1ax.config_hash"][:36] in log
        for name in ["source_gguf_sha256","checkpoint_sha256"]:
            assert re.search(r"control\."+name+r" str += "+meta["metadata"]["control."+name][:36],log)
    batches = re.split(r"new prompt, n_ctx_slot = 512, n_keep = 0, task.n_tokens = ",log)[1:]
    proposals[arm] = {}
    for key,batch in zip(run.keys,batches,strict=True):
        inp = run.load(folder / f"{key}.json")
        tokens = inp["response"]["tokens"]
        length = len(inp["ids"])
        assert int(batch.splitlines()[0]) == length
        sent = re.findall(r"generate_draft: id=(\d+), #tokens=(\d+), #draft=(\d+), pos_next=(\d+)",batch)
        received = re.findall(r"add accepted tokens: sampled=(\d+), ids.size=(\d+), n_draft=(\d+)",batch)
        rounds = {}
        offset = 0
        for start,end in zip(sent,received,strict=True):
            anchor,nt,p,position = map(int,start)
            last,size,q = map(int,end)
            assert nt == position == length + offset and anchor == tokens[offset]
            assert p == q and 1 <= p <= 3 and 1 <= size <= p+1
            rounds[offset+1] = (p,size-1)
            offset += size
            assert last == tokens[offset]
        proposals[arm][key] = rounds
        timing = inp["response"]["timings"]
        assert sum(p for p,a in rounds.values()) == timing["draft_n"]
        assert sum(a for p,a in rounds.values()) == timing["draft_n_accepted"]
        if key != "warm":
            stats = results[arm]["rows"][key]
            assert len(rounds) == stats["rounds"]
            assert [sum(a>=n for p,a in rounds.values()) for n in (1,2,3)] == stats["positions"]

comparison = {}
for key in run.keys:
    old,new = [r[key] for r in proposals.values()]
    common = sorted(old.keys() & new.keys())
    assert all(old[x][0] == new[x][0] for x in common)
    diff = {x:[old[x][0],old[x][1],new[x][1]] for x in common if old[x][1] != new[x][1]}
    if diff:
        first = min(diff)
        assert [(k,v) for k,v in old.items() if k < first] == [(k,v) for k,v in new.items() if k < first]
    comparison[key] = dict(shared_prefixes=len(common),changed=len(diff),width_raw_accepted_step2_accepted=diff)
    print(key,comparison[key])
assert any(comparison[k]["changed"] for k in run.keys[1:])
print("LIVE_AUDIT_OK")
print(json.dumps(dict(arms=results, prefix_comparison=comparison),indent=2))
