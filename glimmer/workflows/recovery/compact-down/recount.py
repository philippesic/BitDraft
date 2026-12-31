import json, re, sys
from pathlib import Path

root=Path(sys.argv[1])
def read(p):
    return json.loads(p.read_bytes())
def signature(r):
    return [r['ids']]+[r['response'][f] for f in ('tokens','content','stop','stop_type','stopping_word')]
natural=Path('../final-projections/tables.log').read_text().split('natural | total | ')[1].splitlines()
keys=natural[0].split(' | ')
assert keys==['code','prose','math','code2','long']
expected={parts[0]:parts[1:] for line in natural[1:] if (parts:=line.split(' | '))}
tags={'target':None,'w1':'w','down':'d','ud':'ud','hybrid':'gud','matched':'q'}
def read_pair(t):
    return (t.get('draft_n_accepted',0),t.get('draft_n',0))
def fmt(a,b):
    return f'{a}/{b}'
timing={}
for arm,tag in tags.items():
    timing[arm]=[]
    dirs=sorted(root.glob('[0-9][0-9]-'+arm))
    assert len(dirs)==2
    for folder in [root/('probe-'+arm),*dirs]:
        isprobe=folder.name.startswith('probe-')
        args=read(folder/'argv.json')
        assert any(a.startswith('LD_PRELOAD=') for a in args)==isprobe
        assert ('BITDRAFT_PACK_TRACE=1' in args)==isprobe and 'BITDRAFT_PACK_W1WIDE=0' in args
        log=(folder/'server.log').read_text()
        assert ('RESCUE ' in log)==(isprobe and tag!=None)
        if isprobe and tag in ('w','d','ud','gud'):
            bits=next(line for line in log.splitlines() if 'BITDRAFT_PACK_W1 summary' in line)
            n={'w':15,'d':14,'ud':13,'gud':12}[tag]
            assert f'down_narrow={19*n} ' in bits
            assert f"pack_tiled={19*dict(w=10,d=9,ud=9,gud=8)[tag]} " in bits
        if arm in ('target','w1','hybrid','matched'):
            old=Path('../compact-hybrid/panel01')/('probe-'+arm)/'server.log'
            assert re.findall('^bitdraft_dc_summary .*$',log,re.M)==re.findall('^bitdraft_dc_summary .*$',old.read_text(),re.M)
        counts=[]
        overhead=[]
        wall=[]
        for k in ['warm',*keys]:
            row=read(folder/(k+'.json'))
            assert signature(row)==signature(read(root/'01-target'/(k+'.json')))
            if k=='warm': continue
            t=row['response']['timings']
            counts.append(read_pair(t))
            wall.append(row['wall'])
            overhead.append(1000*row['wall']-t['prompt_ms']-t['predicted_ms'])
        pairs=[fmt(*map(sum,zip(*counts)))]+[fmt(*x) for x in counts]
        if tag: assert pairs==expected[tag], (arm,pairs,expected[tag])
        if not isprobe:
            timing[arm].append(wall)
            print(folder.name,'counts',*pairs,'overhead sum, max ms',round(sum(overhead),3),round(max(overhead),3),'total s',round(sum(wall),6))
for arm,pair in timing.items():
    sec=sum(map(sum,pair))
    print(arm,'pooled',f'{1600/sec:.5f}')
    if arm not in ('down','ud'): continue
    for ctl in ('w1','down','hybrid','matched'):
        if arm==ctl: continue
        ref=timing[ctl]
        speed=[sum(c)/sum(x)-1 for c,x in zip(ref,pair,strict=True)]
        print(arm,'vs',ctl,'each order >=3%',min(speed)>=.03,'forward/reverse',*(f'{v:+.3%}' for v in speed))
        for i,k in enumerate(keys):
            lost=sum(p[i]-c[i] for p,c in zip(pair,ref,strict=True))
            print(k,f'{lost*1000:+.3f} ms',f'{sum(c[i] for c in ref)/sum(p[i] for p in pair)-1:+.3%}')
print('RECOUNT_PASS')
