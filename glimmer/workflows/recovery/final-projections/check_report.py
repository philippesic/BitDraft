from pathlib import Path
import json
doc=Path('RESULT.md').read_text()
log=Path('audit.log').read_text()
arms=['w','g','u','d','gu','gd','ud','gud','q']
tables=[a for a in doc.split('\n\n') if a.startswith('|')]
def rows(table,labels):
    return {t:[x.strip().replace('−','-').replace(' ','') for x in r.split('|')[2:-1]] for t,r in zip(labels,table.splitlines()[2:],strict=True)}
def fmt(v):
    return f'{v:+}' if v else '0'
def rate(v):
    return '/'.join(map(str,v))
def values(p):
    return {t:json.loads(r) for t,r in [l.split(' ',1) for l in log.split('\n'+p+'\n')[1].splitlines()[:9]]}
total=values('total')
costs={t:float(v) for t,v in [r.split()[::2][:2] for r in Path('cost.log').read_text().splitlines()[1:]]}
costs['q']=costs['gud']*5
for t,row in rows(tables[0],arms).items():
    a=total[t]
    expected=[f"{costs[t]:.2f}" if t!='w' else '0',str(a['prefix']),fmt(a['net']),rate([a['gain'],a['loss']]),rate(a['longer_shorter']),str(a['overlap4']),rate(a['through'])]
    assert row==expected,(row,expected)
prompts=['code','prose','math','code2','long']
for t,row in rows(tables[1],arms[1:-1]).items():
    for p,cell in zip(prompts,row,strict=True):
        a=values(p)[t]
        assert cell==fmt(a['net'])+'('+rate([a['gain'],a['loss']])+')'
for t,row in rows(tables[2],arms).items():
    a=total[t]
    expected=[f"{a['mrr']:.4f}"[1:],rate(a['rank_better_worse']),str(a['raw']),str(a['first16']),f"{a['fixed']:.3f}".lstrip('0'),fmt(a['selection']),fmt(a['absent'])]
    assert row==expected,(row,expected)
assert len(tables)==4
if tables:
    for t,row in rows(tables[3],arms).items():
        assert row==[rate(values(p)[t]['accepted_proposed']) for p in ['total',*prompts]]
print('Checked',len(tables),'tables')
