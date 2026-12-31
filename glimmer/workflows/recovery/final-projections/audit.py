from pilot import *
import json
from itertools import permutations
from statistics import mean

prior={'__name__':'original','__file__':str(L/'pilot.py')}
exec((L/'pilot.py').read_text(),prior)
reference=prior['reference']

def reader(use_prior):
    env={'__name__':'reader','__file__':str((L if use_prior else D)/'pilot.py')}
    exec(Path(env['__file__']).read_text(),env)
    env['reference']=reference
    exec((L/'analyze.py').read_text().split('from pilot import *')[1].split('def summarize')[0],env)
    return env['dense'],env['read']

def evidence(path,naturalpath=None):
    old,oldlive=reader(True)
    new,newlive=reader(False)
    assert (L/'ids.bin').read_bytes()==b''.join(struct.pack('<35i',*r) for r in reference())
    data={}
    schedules={}
    for t in ['w','gud','g','u','d','gu','gd','ud','q']:
        control={'w':'w','gud':'4','q':'q'}.get(t)
        if control:
            ref=old(L/'dense02'/control)
            assert len(ref[1])==820
        if t=='q':
            data[t],raw=ref
        else:
            data[t],raw=new(D/path/t)
            if control:
                assert (data[t],raw)==ref
                assert (D/path/t/'rank.txt').read_bytes()==(L/'dense02'/control/'rank.txt').read_bytes()
                fm.match((D/path/t/'stream.bin').read_bytes(),(L/'dense02'/control/'stream.bin').read_bytes())
        assert list(data[t])==list(data['w'])
        assert all(len(row)==3 for row in [v[0] for k,v in raw.items() if k in data[t]])
        if naturalpath:
            if control:
                live_ref=oldlive(L/'live01'/control)
            actual,schedule=live_ref if t=='q' else newlive(D/naturalpath/t)
            if control: assert (actual,schedule)==live_ref
            assert all(raw[k]==r for k,r in actual.items())
            schedules[t]={k:(a,p) for k,(p,a) in schedule.items() if k!='warm'}
            print('natural',t,'dense matches',len(actual),'measured',sum(k!='warm' for k,i in actual))
        simulated={}
        for k in b.KEYS[1:]:
            a=p=i=0
            while i<158:
                gold,draft,*_=raw[k,i]
                n=min(3,158-i)
                count=next((j for j in range(n) if gold[j]!=draft[j]),n)
                i+=count+1
                a+=count
                p+=n
            simulated[k]=(a,p)
        if naturalpath:assert schedules[t]==simulated
        else:schedules[t]=simulated
    for t,expected in [('w',1104),('q',1562),('gud',1315)]:
        assert sum(x['p'] for x in data[t].values())==expected
    return data,schedules

def metrics(data,schedules,keys):
    base=data['w']
    def units(t):
        return {(k,i) for k in keys for i in range(data[t][k]['p'])}
    initial=units('w')
    full=units('gud')
    q=units('q')
    out={}
    for t,r in data.items():
        arm=units(t)
        win=arm-initial
        loss=initial-arm
        def changes(f):
            d=[r[k][f]-base[k][f] for k in keys]
            return sum(x>0 for x in d),sum(x<0 for x in d)
        def count(f):return sum(r[k][f] for k in keys)
        signed=Counter()
        for k in keys:
            delta=r[k]['p']-base[k]['p']
            if delta:
                shorter=base[k] if delta>0 else r[k]
                signed['selection' if shorter['covered'][shorter['p']] else 'absent']+=delta
        assert sum(signed.values())==len(win)-len(loss)
        out[t]=dict(prefix=len(arm),gain=len(win),loss=len(loss),net=len(win)-len(loss),overlap4=len(win&full),overlapQ=len(win&q),
            loss4=len(loss-full),lossQ=len(loss-q),longer_shorter=changes('p'),rank_better_worse=changes('mrr'),raw_changes=changes('raw'),
            choice_changes=changes('first'),selection=signed['selection'],absent=signed['absent'],ties=count('ties'),
            raw=count('raw'),first16=count('firstcov'),all16=count('cov'),through=[sum(r[k]['p']>=i for k in keys) for i in (1,2,3)],
            margin=mean(r[k]['margin'] for k in keys),fixed=mean(r[k]['union'] for k in keys),mrr=mean(r[k]['mrr'] for k in keys),
            rank=mean(r[k]['rank'] for k in keys),accepted_proposed=list(map(sum,zip(*(schedules[t][p] for p in sorted({k[0] for k in keys}))))))
    return out

def main(path,livepath=None):
    data,schedules=evidence(path,livepath)
    keys=list(data['w'])
    group={'total':keys,**{p:[k for k in keys if k[0]==p] for p in b.KEYS[1:]}}
    print('Measured natural' if livepath else 'Simulated natural')
    for groupname,subkeys in group.items():
        m=metrics(data,schedules,subkeys)
        print(groupname)
        for t,a in m.items():
            print(t,json.dumps(a,separators=(',',':')))
        for f in ['prefix','mrr','accepted_proposed']:
            def value(mask):
                v=m[tags[mask]][f]
                return v[0] if isinstance(v,list) else v
            marginal={i:[] for i in [1,2,4]}
            for order in permutations(marginal):
                mask=0
                for i in order:
                    marginal[i].append(value(mask|i)-value(mask))
                    mask|=i
            share=[mean(v) for v in marginal.values()]
            assert abs(sum(share)-value(7)+value(0))<1e-7
            print('Shapley gate up down',groupname,f,*[round(x,6) for x in share])
    for t,row in data.items():
        d={k:row[k]['p']-data['w'][k]['p'] for k in keys}
        print('stability',t,'leave-one-out',*[sum(x for k,x in d.items() if k[0]!=p) for p in b.KEYS[1:]],
            'stride3',*[sum(x for k,x in d.items() if k[1]%3==i) for i in range(3)],'drop156',sum(x for k,x in d.items() if k[1]!=156))
        focus=[k for k in keys if data['w'][k]['firstcov'] and not data['w'][k]['first'] and data['q'][k]['first']]
        assert len(focus)==125
        print('selection gap',t,'wins',sum(row[k]['first'] for k in focus),'fixed',round(mean(row[k]['union'] for k in focus),6))
    print('AUDIT_PASS')

if __name__=='__main__':main(*sys.argv[1:])
