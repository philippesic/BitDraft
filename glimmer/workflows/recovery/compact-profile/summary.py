import json, statistics as st, sys
from pathlib import Path
from collections import Counter
def results(job):
    return [json.loads(p.read_text()) for p in sorted(Path(job).glob('*/result.json'),key=lambda p:int(p.parent.name.split('-')[0]))]
for job in sys.argv[1:]:
    rows=results(job)
    for r in rows:
        print(job,r['tag'],Counter(r['splits']),r['dispatch'])
        if 'steady' in r:
            print(r['peak'],r['steady'],r['steady_range'],r['max_gap_ms'],r['samples'],r['counts'],[h[:12] for h in r['hashes']])
        elif 'hidden' in r:
            print(r['hidden'][:12],r['logits'][:12],*[v[:12] for v in r['lattice'].values()])
        else:
            times=r['us']
            print(round(st.median(times),2),round(st.mean(times),2),[round(st.median(times[i:i+64]),1) for i in range(0,len(times),64)])
            for l in [r['first'],r['last']]: print(*[v[:12] for v in l.values()])
