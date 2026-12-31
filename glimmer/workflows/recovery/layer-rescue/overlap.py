from analyze import *
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):
    data={t:dense(D/sys.argv[1]/t)[0] for t in tags}
w,q=[data[t] for t in tags[:2]]
def signed(keys,t):
    return [data[t][k]['p']-w[k]['p'] for k in keys]
for prompt in (*b.KEYS[1:],'all'):
    keys=[k for k in w if prompt=='all' or k[0]==prompt]
    print(prompt)
    for t in tags[1:]:
        d=signed(keys,t)
        print(t,sum(d),sum(x for x in d if x>0),sum(x for x in d if x<0),round(mean(data[t][k]['union']-w[k]['union'] for k in keys),4))
def units(t,way):
    return {(k,j) for k in w for j in range(1,4) if (data[t][k]['p']>=j)-(w[k]['p']>=j)==way}
for way in [1,-1]:
    A=units('q',way)
    H={t:units(t,way) for t in tags[2:]}
    counts=Counter(sum(e in h for h in H.values()) for e in A)
    U=set.union(*H.values())
    print('way',way,'Q',len(A),'any',len(U),'Q and any',len(A&U),'Q hist',dict(sorted(counts.items())))
    for t,h in H.items():
        print(t,len(h),'Q and H',len(h&A),'unique Q',len((h&A)-set.union(*(g for u,g in H.items() if u!=t))),'Q outside 4',len((h&A)-H['4']))
print('457 ties in residual include',sum(all(data[t][k]['p']==w[k]['p'] for t in tags) for k in w),'all equal')
for t in tags:
    d=signed(w,t)
    print(t,'fraction',round(100*sum(d)/458,2),'MiB / 100 net',round(100*173961216/(1<<20)/sum(d),2) if sum(d)>0 and t.isdigit() else '-')
