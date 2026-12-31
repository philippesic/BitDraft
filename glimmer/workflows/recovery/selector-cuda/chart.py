import json
from pathlib import Path

report = json.loads((Path(__file__).parent / "report.json").read_text())
engines = {
    "cuda": "CUDA · FA on",
    "plain": "CUDA · FA off",
    "native": "CPU GGML",
    "python": "PyTorch",
}
scenarios = {"w4d3": "4 slots · depth 3", "w6d5": "6 slots · depth 5"}
limit = max(
    abs(n)
    for scenario in scenarios
    for e in engines
    for n in report["scores"][scenario][e]["leave_one_range"]
)
print("""<!doctype html><html><head><meta charset="utf-8">
<style>
body{font-family:var(--font-sans);color:var(--foreground);margin:0;font-size:13px}
.legend{font-size:12px;line-height:1.5;color:var(--muted-foreground);margin:4px 0 10px}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}
h3{margin:0 0 10px;font-size:13px;font-weight:600}
.row,.axis{display:grid;grid-template-columns:98px 1fr 27px;align-items:center;gap:8px}
.row{height:31px}.row:first-of-type{font-weight:650}
.track{position:relative;height:100%;background:linear-gradient(to right,transparent calc(50% - .6px),var(--muted-foreground) calc(50% - .6px),var(--muted-foreground) calc(50% + .6px),transparent calc(50% + .6px))}
b,i{position:absolute;display:block;top:50%;color:var(--bar)}
b{border-top:3px solid;opacity:.65;transform:translateY(-50%)}
b:before,b:after{position:absolute;top:-6px;width:1.5px;height:9px;content:"";background:currentColor}
b:after{right:0}i{background:currentColor;width:10px;height:10px;border-radius:50%;transform:translate(-50%,-50%)}
.val{font-variant-numeric:tabular-nums;text-align:right;font-weight:600}
.axis{font-size:11px;color:var(--muted-foreground);margin:4px 0}
.axis div{display:grid;grid-template-columns:1fr 1fr 1fr;text-align:center}
.axis div span:first-child{text-align:left}.axis div span:last-child{text-align:right}
@media(max-width:595px){main{grid-template-columns:1fr;gap:14px}}
</style></head><body>
<strong>Change in matching prefix tokens after two updates</strong>
<div class="legend">Dots show all 59 starts. Lines span the results when omitting any one start. Positive values favor the update.</div><main>""")
for scenario, title in scenarios.items():
    print(f"<section><h3>{title}</h3>")
    for e, label in engines.items():
        r = report["scores"][scenario][e]
        gain = r["gain"]
        lo, hi = r["leave_one_range"]
        color = "var(--chart-2)" if e == "cuda" else "var(--chart-1)"
        value = f"{gain:+d}" if gain else "0"
        print(f"""<div class="row" style="--bar:{color}" title="{label} · {r["raw"]["prefix"]} → {r["step2"]["prefix"]} · omit one [{lo:+d}, {hi:+d}]">
        <span>{label}</span><div class="track"><b style="left:{50 + 50 * lo / limit}%;width:{50 * (hi - lo) / limit}%"></b>
        <i style="left:{50 + 50 * gain / limit}%"></i></div><span class="val">{value}</span></div>""")
    print(
        f'<div class="axis"><span></span><div><span>−{limit}</span><span>0</span><span>+{limit}</span></div></div></section>'
    )
print("</main></body></html>")
