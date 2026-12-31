from audit import *
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):
    data,schedules=evidence(*sys.argv[1:])
for missing,letter in enumerate('gud'):
    bit=2**missing
    for i,src in enumerate(tags):
        if i&bit:continue
        dst=tags[i|bit]
        x,y=data[src],data[dst]
        print(src,'->',dst)
        for p in ['total',*b.KEYS[1:]]:
            keys=[k for k in x if p=='total' or k[0]==p]
            delta=[y[k]['p']-x[k]['p'] for k in keys]
            rank=[y[k]['rank']-x[k]['rank'] for k in keys]
            live=sum(schedules[dst][k][0]-schedules[src][k][0] for k in schedules[src] if p=='total' or p==k)
            print(p,'prefix',sum(delta),'won',sum(max(d,0) for d in delta),'lost',-sum(min(d,0) for d in delta),
              'better',sum(z<0 for z in rank),'worse',sum(z>0 for z in rank),'accepted',live)
