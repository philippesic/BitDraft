import json,sys,re
from pathlib import Path
from statistics import mean
out=Path(sys.argv[1])
runs=json.loads((out/'results.json').read_text())
arms=['target','w1','down']
keys=['code','prose','math','code2']
def response(f,k):return json.loads((f/(k+'.json')).read_text())
ref=out/'forward-target'
for name in ['nvl02/0b','nvl03/wc/0t']:
    old=Path('../hunts/nvfp4-live')/name
    print(name)
    for k in ['warm',*keys]:
        a,b=response(ref,k),response(old,k)
        assert a['ids']==b['ids']
        a,b=a['response'],b['response']
        diff=[i for i,(x,y) in enumerate(zip(a['tokens'],b['tokens'],strict=True)) if x!=y]
        print(k,len(diff),diff[:1],{f:a[f]==b[f] for f in ('tokens','content','stop_type','stop','stopping_word')})
def aggregate(xs):
    return {k:sum(x[k] for x in xs) for k in xs[0] if k not in ('mib','tps')}
def speed(x):return x['tokens']/x['wall']
def show(phase,tot):
    print(phase)
    for arm,x in tot.items():
        print(arm,round(x['wall'],6),round(speed(x),4),round(speed(x)/speed(tot['target']),5),x['accepted'],x['proposed'],round(100*x['accepted']/max(1,x['proposed']),3),x['rounds'],[x[k] for k in ('first','second','third')],round(x['prefill'],6),round(x['decode'],6))
    print('down vs W1 %',round(100*(speed(tot['down'])/speed(tot['w1'])-1),4))
for r in runs:
    print(r['folder'],r['idle'],r['minimum'],r['expected'],[z['mib'] for z in r['data'].values()])
timed=runs[3:]
for phase in ['forward','reverse','pooled']:
    show(phase,{a:aggregate([r['total'] for r in timed if r['arm']==a and (phase=='pooled' or phase in r['folder'])]) for a in arms})
for key in keys:
    show(key,{a:aggregate([r['data'][key] for r in timed if r['arm']==a]) for a in arms})
    d,w=[aggregate([r['data'][k] for r in timed if r['arm']==a for k in keys if k!=key]) for a in ('down','w1')]
    print('leave out %',100*(speed(d)/speed(w)-1))
def request_time(a,k,phase):
    return next(r['data'][k]['wall'] for r in timed if r['arm']==a and phase in r['folder'])
for k in keys:
    print(k,'W1,down seconds forward then reverse',*[round(request_time(a,k,p),5) for p in ('forward','reverse') for a in ('w1','down')])
best={a:sum(min(request_time(a,k,p) for p in ('forward','reverse')) for k in keys) for a in ('w1','down')}
print('lower time per case, sensitivity only',best,100*(best['w1']/best['down']-1))
saved={k:sum(request_time('w1',k,p)-request_time('down',k,p) for p in ('forward','reverse')) for k in keys}
print('saved seconds by case',saved,'code2 fraction',saved['code2']/sum(saved.values()))
