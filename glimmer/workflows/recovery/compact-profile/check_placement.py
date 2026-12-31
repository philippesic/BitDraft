from collections import Counter
from pathlib import Path
import sys
def summarize(p):
    rows=[dict(pair.split('=') for pair in s.split()[1:]) for s in p.read_text().splitlines() if s.startswith('graph ')]
    print(p, len(rows),Counter((r['cuda'],r['other'],r['w1'],r['lattice'],r['tok_rows'],r['out_rows']) for r in rows).most_common(10))
    print('non-CUDA',Counter(s for s in p.read_text().splitlines() if s.startswith('other ')).most_common(10))
    assert rows and all(r['status']=='0' and r['other']=='0' and int(r['cuda'])>0 for r in rows)
    t=[r for r in rows if int(r['cuda']) in {1546,1551}]
    d=[r for r in rows if int(r['cuda']) in {271,284,286,299}]
    assert all(r in t or r in d or (r['cuda']=='39' and r['tok']==r['out']=='(nil)') for r in rows)
    assert all(r['w1']=='0' for r in rows if r not in d)
    assert t and bool(d)!=(p.parent.name.endswith('-t'))
    for key in ['tok','out']:
        assert len({r[key] for r in t+d})==1 and t[0][key]!='(nil)'
    if d:
        assert d[0]['tok_rows']==d[0]['out_rows']=='2' and len(d)>1
        assert all(r['tok_rows']==r['out_rows']=='16' and int(r['w1'])==(15 if '-w' in str(p.parent.name) else 0) for r in d[1:])
    print('nodes',sum(int(r['cuda']) for r in rows))
    print('shared',t[0]['tok'],t[0]['out'],'target',len(t),'draft',len(d),'inject',len(rows)-len(t)-len(d))
if __name__=='__main__':
    for p in sorted(Path(sys.argv[1]).glob('*/placement.log')): summarize(p)
