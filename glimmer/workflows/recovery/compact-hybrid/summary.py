from panel import b, ARMS, D, REF, live, sys, Path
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
totals={}
for key in b.KEYS:
    refs=[b.read(out/name/(key+'.json')) for name in data]
    for r in refs:
        assert r['ids']==refs[4]['ids'] and all(r['response'][k]==refs[4]['response'][k] for k in live.FIELDS)
print('All 72 signatures and prompt IDs identical by fixture, including both fresh target controls')
print('arm, seconds wall / prefill / decode, tok/s HTTP / prefill / decode, vs target, forward / reverse, accepted/proposed each pass, share, warm / last MiB')
for a,rows in passes.items():
    x,y=rows
    assert x['dc']==y['dc']==data['probe-'+a]['dc']
    assert all(pair(x['rows'][k])==pair(y['rows'][k])==pair(data['probe-'+a]['rows'][k]) for k in b.KEYS)
    z=totals[a]={k:x['total'][k]+y['total'][k] for k in x['total']}
    assert z['output']==1600 and z['prompt']==5144
    print(a,*(f'{z[k]:.6f}' for k in ('wall','prefill','decode')),*(f'{v:.4f}' for v in (pooled(a),5144/z['prefill'],decode(a),pooled(a)/pooled('target'),*split(a))),pair(x['total']),f'{share(z):.4%}',[r['memory_mib'] for r in rows])
print('per prompt',*ARMS,'hybrid vs W1, vs matched')
for k in b.KEYS:
    print(k,*(pair(passes[a][0]['rows'][k]) for a in ARMS))
    if k!='warm':
        for metric in ('wall','prefill','decode'):
            print(metric,*(f"{sum(r['rows'][k][metric] for r in passes[a]):.6f}" for a in ARMS))
        print('HTTP',*(f'{320/wall(a,k):.3f}' for a in ARMS),*(f"{wall(a,k)/wall('hybrid',k)-1:+.3%}" for a in ('w1','matched')))
for a in ('target','w1','matched'):
    print('hybrid vs',a,'HTTP pooled, forward, reverse',f"{pooled('hybrid')/pooled(a)-1:+.4%}",*(f'{x/y-1:+.4%}' for x,y in zip(split('hybrid'),split(a),strict=True)), 'decode', f"{decode('hybrid')/decode(a)-1:+.4%}", 'delta wall s',f"{totals['hybrid']['wall']-totals[a]['wall']:+.6f}",'delta share pp',f"{100*(share(totals['hybrid'])-share(totals[a])):+.4f}", 'MiB delta',[[h-c for h,c in zip(x['memory_mib'],y['memory_mib'],strict=True)] for x,y in zip(passes['hybrid'],passes[a],strict=True)])
for desc,f in [('HTTP',pooled),('decode',decode),('wall',lambda a:totals[a]['wall']),('acceptance',lambda a:share(totals[a])),('accepted',lambda a:totals[a]['accepted'])]:
    print('fraction recovered',desc,f"{(f('hybrid')-f('w1'))/(f('matched')-f('w1')):.4%}")
sizes=[p.stat().st_size for p in [live.RAW/'w1a8-Q4_K.gguf',D/'w1a8-last-Q4_K.gguf',live.RAW/'matched-Q4_K.gguf']]
for size in sizes:
    print('bytes',size,'MiB',size/2**20,'hybrid delta',sizes[1]-size,(sizes[1]-size)/2**20,f'{sizes[1]/size-1:+.3%}')
print('HTTP tok/s gained per 100 MiB of file size W1->hybrid, hybrid->matched',*(f'{(pooled(b)-pooled(a))*100*2**20/(sizes[i+1]-sizes[i]):.4f}' for i,(a,b) in enumerate([('w1','hybrid'),('hybrid','matched')])))
for k in b.KEYS[1:]:
    def leave(a): return totals[a]["wall"]-wall(a,k)
    print("excluding",k, "hybrid HTTP change vs W1, matched",*(f"{leave(a)/leave('hybrid')-1:+.3%}" for a in ("w1","matched")))
for a in ARMS: print(a,passes[a][0]['dc'])
print('SUMMARY_PASS')
