from panel import b, ARMS, FILES, D, live, sys
out=D/sys.argv[1]
data=b.read(out/'results.json')
assert list(data)==['probe-'+a for a in ARMS]+[f'{i:02}-{a}' for i,a in enumerate([*ARMS,*reversed(ARMS)],1)]
passes={a:[v for k,v in data.items() if v['arm']==a and not k.startswith('probe')] for a in ARMS}
def pair(r):
    return f"{r['accepted']}/{r['proposed']}"
def share(r):
    return r['accepted']/r['proposed'] if r['proposed'] else 0.
def pooled(a):
    return 1600/totals[a]['wall']
def decode(a):
    return 1590/totals[a]['decode']
def split(a):
    return [800/r['total']['wall'] for r in passes[a]]
def wall(a,k):
    return sum(r['rows'][k]['wall'] for r in passes[a])
def first(a,k):
    return passes[a][0]['rows'][k]
totals={}
for key in b.KEYS:
    refs=[b.read(out/name/(key+'.json')) for name in data]
    for r in refs:
        assert r['ids']==refs[6]['ids'] and all(r['response'][k]==refs[6]['response'][k] for k in live.FIELDS)
print('All 108 signatures and prompt IDs identical by fixture, including both fresh target controls')
print('arm, seconds wall / prefill / decode, tok/s HTTP / prefill / decode, vs target, forward / reverse, accepted/proposed each pass, share, warm / last MiB')
for a,rows in passes.items():
    x,y=rows
    assert x['dc']==y['dc']==data['probe-'+a]['dc']
    assert all(pair(x['rows'][k])==pair(y['rows'][k])==pair(data['probe-'+a]['rows'][k]) for k in b.KEYS)
    z=totals[a]={k:x['total'][k]+y['total'][k] for k in x['total']}
    assert z['output']==1600 and z['prompt']==5144
    print(a,*(f'{z[k]:.6f}' for k in ('wall','prefill','decode')),*(f'{v:.4f}' for v in (pooled(a),5144/z['prefill'],decode(a),pooled(a)/pooled('target'),*split(a))),pair(x['total']),f'{share(z):.4%}',[r['memory_mib'] for r in rows])
print('per prompt',*ARMS)
for k in b.KEYS:
    print(k,*(pair(first(a,k)) for a in ARMS))
    if k=='warm': continue
    for metric in ('wall','prefill','decode'):
        print(metric,*(f"{sum(r['rows'][k][metric] for r in passes[a]):.6f}" for a in ARMS))
    print('HTTP',*(f'{320/wall(a,k):.3f}' for a in ARMS))
    for h in ('down','ud'):
        for a in ('w1','down','hybrid','matched'):
            if a==h: continue
            diff=[f"{y['rows'][k]['wall']/x['rows'][k]['wall']-1:+.2%}" for x,y in zip(passes[h],passes[a],strict=True)]
            print(k,h,'vs',a,'delta accepted, HTTP pooled, fwd, rev, delta wall s',first(h,k)['accepted']-first(a,k)['accepted'],f"{wall(a,k)/wall(h,k)-1:+.3%}",*diff,f"{wall(h,k)-wall(a,k):+.5f}")
for h in ('down','ud','hybrid','matched'):
    for a in ARMS:
        if a==h: continue
        print(h,'vs',a,'HTTP pooled, forward, reverse',f"{pooled(h)/pooled(a)-1:+.4%}",*(f'{x/y-1:+.4%}' for x,y in zip(split(h),split(a),strict=True)), 'decode', f"{decode(h)/decode(a)-1:+.4%}", 'delta wall s',f"{totals[h]['wall']-totals[a]['wall']:+.6f}",'delta share pp',f"{100*(share(totals[h])-share(totals[a])):+.4f}", 'MiB delta',[[m-c for m,c in zip(x['memory_mib'],y['memory_mib'],strict=True)] for x,y in zip(passes[h],passes[a],strict=True)])
    for a in ('hybrid','matched'):
        for desc,f in [('HTTP',pooled),('decode',decode),('wall',lambda a:totals[a]['wall']),('acceptance',lambda a:share(totals[a])),('accepted',lambda a:totals[a]['accepted'])]:
            print(h,'fraction recovered vs',a,desc,f"{(f(h)-f('w1'))/(f(a)-f('w1')):.4%}")
    for k in b.KEYS[1:]:
        def leave(a): return totals[a]["wall"]-wall(a,k)
        print("excluding",k,h,"HTTP change vs W1, down, whole, matched",*(f"{leave(a)/leave(h)-1:+.3%}" for a in ("w1","down","hybrid","matched")))
for a,p in FILES.items():
    size=p.stat().st_size
    print(a,'bytes',size,'MiB',size/2**20,'delta W1 MiB',(size-FILES['w1'].stat().st_size)/2**20)
for a,h in zip(FILES,list(FILES)[1:]):
    m=passes[h][0]['memory_mib'][1]-passes[a][0]['memory_mib'][1]
    print(a,'to',h,'extra HTTP tok/s per 100 additional server MiB',f'{(pooled(h)-pooled(a))*100/m:.4f}')
for a in ARMS: print(a,passes[a][0]['dc'])
print('SUMMARY_PASS')
