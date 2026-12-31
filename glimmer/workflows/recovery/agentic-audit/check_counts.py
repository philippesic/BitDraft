from census import *


def read(name):
    d = json.loads((D / (name + ".json")).read_bytes())
    write(name + ".json", d)
    return d


def add(rows, key):
    return sum(row.get(key, 0) for row in rows)


report = read("census")
assert report["report"] == sha256_file(R / "report.json")
assert report["prefix_only_all_six_terminal"] and report["cal_prefix_only_refs"] == 6
c = report["counts"]
terminal = [v for k, v in c.items() if k.startswith("terminal-")]
swe = list(read("swe").values())
assert add(c.values(), "rows") == add(c.values(), "trio_all") == 60000
assert (
    add(terminal, "rows")
    == add(terminal, "all_six_terminal_cal")
    == add(terminal, "pinned_layout")
    == 44786
)
assert add(swe, "n") == add(swe, "call_type_sufficient_both") == 15214
assert add(swe, "issue_any") == 385 and add(swe, "raw_family") == 5
assert add(swe, "sample") == add(swe, "sample_user_word_span") == 750
assert add(swe, "sample_history_any") == 728
t = read("terminal")
x = t["terminal-synthetic"]
assert [
    x[s]
    for s in (
        "all",
        "trio_six",
        "trio_six_noedge",
        "narrow_n",
        "narrow_residual",
        "narrow_detached_state_or_residual",
    )
] == [31727, 24108, 594, 340, 339, 340]
assert (
    x["compatible_plain"] == 1
    and not x["compatible_strict_state_plain"]
    and not x.get("compatible_thinking", 0)
)
b = read("blocks")["counts"].values()
assert add(b, "n") == 528 and add(b, "comparison_any_terminal_cal") == 526
assert add(b, "assistant_24_shared_with_any_terminal_cal_same_role") == 506
fixtures = read("controlled")
assert fixtures["independent_plain"] == 960 and fixtures["independent_thinking"] == 240
assert all(fixtures["shared_instruction_" + k] == 24 for k in TRIO | {"rejected"})
print("aggregate checks passed")
