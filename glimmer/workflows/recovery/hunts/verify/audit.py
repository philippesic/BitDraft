from pathlib import Path
import json,sys,collections
pilot=Path('../../../glimmer-pilot/dc_b1_sk8')
base={}
agg=collections.defaultdict(list)
for name in sys.argv[1:]:
    for folder in sorted(Path(name).glob('*-*')):
        i,d,t=map(int,folder.name.split('-'))
        log=(folder/'server.log').read_text()
        witness=sorted(set(l for l in log.splitlines() if l.startswith(('dc_tile ','dc_wide '))))
        assert 'bitdraft_dc limit=32' in log and witness
        if t==1: assert all(' tile=1 ' in line for line in witness)
        elif d: assert any(' tile=1 ' not in line for line in witness)
        n=0
        wall=0
        pred=0
        counts=[]
        for k in ('warm','code','prose','math','code2','long'):
            row=json.loads((folder/f'{k}.json').read_text())
            ref=json.loads((pilot/'0'/f'{k}.json').read_text())
            r=row['response']
            assert row['ids']==ref['ids'] and r['tokens']==ref['response']['tokens']
            c=tuple(r['timings'].get(key,0) for key in ['draft_n','draft_n_accepted'])
            assert base.setdefault((d,k),c)==c, (folder,k,c,base[d,k])
            if k=='warm':continue
            n+=len(r['tokens'])
            wall+=row['wall']
            pred+=r['timings']['predicted_ms']/1000
            counts.append(c)
        print(folder,round(n/wall,3),round((n-5)/pred,3),list(map(sum,zip(*counts))),len(witness))
        agg[d,t].append((n,wall,pred))
for k,rows in agg.items():
    n,w,p=map(sum,zip(*rows))
    print('pooled',k,len(rows),n,w,round(n/w,3),round((n-5*len(rows))/p,3))
