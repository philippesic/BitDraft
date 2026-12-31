import re
from pathlib import Path

here = Path(__file__).resolve().parent
server = (here / "w1-runtime.log").read_text()
assert server.count("loading draft model '../raw-head/v1/w1a8-Q4_K.gguf'") == 3
assert server.count("DFlash W1A8 v2 admitted") == 3
assert server.count("implementation 'draft-dflash2'") == 3
assert server.count("DFlash target features via host copies") == 3
assert re.findall(r"n_max=(\d+), n_min=0", server) == ["3", "5", "15"]
results = (here / "w1.log").read_text().split("anchor=2060 width=")
assert len(results) == 4
n = 0
for w, report in zip((4, 6, 16), results[1:], strict=True):
    assert report.startswith(f"{w}\n")
    assert "PASS flash=30" in report and "binary_matmuls=90" in report
    assert "repeat exact, no node splits lattice exact" in report
    assert f"native V[12] changed_first_FA={'0' * w} hidden=0" in report
    assert f"native V[13] changed_first_FA=1{'0' * (w - 1)} hidden=1" in report
    assert f"inclusive V[12] changed_first_FA=1{'0' * (w - 1)} hidden=1" in report
    path = here / f"w1-mask-2060-{w}.txt"
    cells = [tuple(map(int, x.split())) for x in path.read_text().splitlines()]
    assert cells == [(l, j, 13 + j, 2060 + w, 2047 + w - j) for l in range(5) for j in range(w)]
    if w != 6:
        assert path.read_bytes() == (here.parent / "native-window" / path.name).read_bytes()
    n += len(cells)
    print(w, [x for x in report.splitlines() if x.startswith(("prefix", "changed proposal"))])
assert n == 130
print("PASS", n, "strict masks")
