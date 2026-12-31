import json,sys
from pathlib import Path
report=Path(sys.argv[1]).read_text()
panels=['total','code','prose','math','code2','long']
groups={}
for p in panels:
    lines=report.split('\n'+p+'\n')[1].splitlines()[:9]
    groups[p]={t:json.loads(s) for t,s in [line.split(' ',1) for line in lines]}
def pair(v):return '/'.join(map(str,v))
for table in ['prefix','rank','natural']:
    print(table,*panels,sep=' | ')
    for t in 'w g u d gu gd ud gud q'.split():
        cells=[]
        for panel in panels:
            row=groups[panel][t]
            if table=='prefix':
                cells.append('{net:+d} ({gain}/{loss})'.format(**row))
            if table=='rank':
                cells.append('{mrr:.4f} '.format(**row)+pair(row['rank_better_worse']))
            if table=='natural':
                cells.append(pair(row['accepted_proposed']))
        print(t,*cells,sep=' | ')
