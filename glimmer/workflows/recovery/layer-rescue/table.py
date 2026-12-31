from analyze import *
import contextlib,io
path,livepath=sys.argv[1:]
data={}
with contextlib.redirect_stdout(io.StringIO()):
    for t in tags:
        x,_=dense(D/path/t)
        y,pairs=read(D/livepath/t)
        data[t]=(x,pairs)
w=data['w'][0]
q=data['q'][0]
for t,(r,pairs) in data.items():
    def changes(keys):
        d=[r[k]['p']-w[k]['p'] for k in keys]
        return f"{sum(d):+d} (+{sum(x for x in d if x>0)}/−{-sum(x for x in d if x<0)})"
    print(t,*[changes([k for k in r if k[0]==key]) for key in b.KEYS[1:]],changes(r),sep=' | ')
    print('natural',t,*[f'{a}/{p}' for p,a in list(pairs.values())[1:]])
    for f in ('margin','union','shared','mrr'):
        chosen=[k for k in r if r[k][f] is not None]
        delta=[r[k][f]-w[k][f] for k in chosen]
        print(t,f,'delta',round(mean(delta),5),'median',round(median(delta),5),'positive',sum(x>0 for x in delta),'negative',sum(x<0 for x in delta))
    for a in ('first','raw'):
        improved=[k for k in r if r[k][a] and not w[k][a]]
        lost=[k for k in r if not r[k][a] and w[k][a]]
        print(t,a,'gains',len(improved),'also q',sum(q[k][a] for k in improved),'losses',len(lost),'also q misses',sum(not q[k][a] for k in lost))
