from pathlib import Path
s=Path('tables.log').read_text().split('natural | total')[1]
assert 'Measured natural' in Path('audit.log').read_text()
print("""
## Natural requests

Accepted / proposed on actual greedy server requests. Each arm follows its own schedule after an acceptance. The Q row uses saved matched requests.

| Q4_K | Total | Code | Prose | Math | Code2 | Long |
|---|---:|---:|---:|---:|---:|---:|""")
for line,name in zip(s.splitlines()[1:],['None','Gate','Up','Down','Gate + up','Gate + down','Up + down','Whole block','Q'],strict=True):
    print('|',name,'|',line.split(' | ',1)[1],'|')
