import json
from pathlib import Path

here = Path(__file__).resolve().parent
folder = here.parent / "selector-cuda"
report = json.loads((folder / "report.json").read_text())["scores"]
chart = (folder / "chart.html").read_text()
cases = ["w4d3", "w6d5"]
rows = [report[c][e] for c in cases for e in ["cuda", "plain", "native", "python"]]
effects = []
for r in rows:
    changes = {k: y - x for k, (x, y) in r["changes"].items()}
    assert sum(changes.values()) == r["gain"]
    vals = [r["gain"] - x for x in [0, *changes.values()]]
    assert [min(vals), max(vals)] == r["leave_one_range"]
    effects.append(changes)
chart = chart.replace(
    "<style>",
    """<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Glimmer · CUDA checkpoint comparison</title><style>
:root{color-scheme:light dark}
header{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
select{background:var(--secondary,Canvas);color:inherit;border:1px solid var(--border,#87878788);border-radius:6px;font:inherit;padding:4px}
""",
)
for name, default in [
    ("chart-2", "#199980"),
    ("chart-1", "#498aca"),
    ("font-sans", "system-ui"),
    ("muted-foreground", "#828282"),
]:
    chart = chart.replace(f"var(--{name})", f"var(--{name},{default})")
chart = chart.replace("<strong>", "<header><strong>").replace(
    "</strong>",
    """</strong>
<select aria-label="Omit one start"><option value="">All 59 starts</option></select></header>""",
)
chart = chart.replace(
    "Dots show all 59 starts. Lines span the results when omitting any one start. Positive values favor the update.",
    "Dots show the selected result. Lines show the range after omitting one of 59 starts. Positive favors the update. Three synthetic prompts. FA means Flash Attention.",
)
chart = chart.replace(
    "</body>",
    """<script>
const effects=DATA
const picker=document.querySelector('select')
const names={long:'Long thinking',leaves:'Short thinking',padded:'Direct'}
const keys=[...new Set(['long-4032','padded-2066','long-2560',...effects.flatMap(e=>Object.keys(e))])]
for(const k of keys){
 const [stream,id]=k.split('-')
 picker.add(new Option('Omit '+names[stream]+' · '+id,k))
}
const signed=n=>n>0?'+'+n:String(n)
const rows=Array.from(document.querySelectorAll('.row'))
for(const row of rows)row.dataset.original=row.title
function update(){
 rows.forEach((row,i)=>{
  const change=effects[i],total=Object.values(change).reduce((x,y)=>x+y,0)
  const result=total-(change[picker.value]||0)
  row.querySelector('i').style.left=(50+result*50/6)+'%'
  row.querySelector('.val').textContent=signed(result)
  row.title=picker.value?'58 starts · '+signed(result):row.dataset.original
 })
}
picker.onchange=update;update()
</script></body>""".replace("DATA", json.dumps(effects)),
)
print(chart, end="")
