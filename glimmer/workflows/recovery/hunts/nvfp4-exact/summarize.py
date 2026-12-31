from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import re,hashlib
root=Path('nve06')
cases=['code','math','prose','code2','long','len2045','len2571']
assert (root/'off/data').read_bytes()==Path('nve01/control/data').read_bytes()==Path('nve02/off/data').read_bytes()
for key in cases:
    assert (root/f'narrow-{key}/data').read_bytes()==Path(f'nve01/{key}/data').read_bytes()
groups=defaultdict(Counter)
times=defaultdict(list)
paths=sorted(root.glob('*/data'))
assert len(paths)==27
for f in paths:
    label=f.parent.name
    log=(f.parent/'log').read_text()
    libs=(f.parent/'maps').read_text().splitlines()
    assert len(libs)==5 and all(Path(lib).parent==Path('build/bin').resolve() for lib in libs)
    assert 'offloaded 53/53 layers to GPU' in log and 'NVIDIA GeForce RTX 5080' in log
    assert 'using full-size SWA cache' in log
    m=re.search(r'bitdraft_dc_summary limit=32 split_kv_cap=8 mmvq=(\d+)\(w>1:(\d+)\)',log)
    assert m and m[1]==m[2]
    dispatch=int(m[1])
    enabled=label.startswith(('all-','wide-')) or (label.startswith('time-') and label.endswith('-1'))
    marked=set(map(int,re.findall(r'^nvfp4_dc width=(\d+) .*threads=128 vdr=4 scalar=1',log,re.M)))
    assert bool(marked)==enabled==bool(dispatch)
    if label.startswith("time-"): assert dispatch==(3*8*9*417 if enabled else 0)
    else: assert dispatch%417==0
    lines=f.read_text().splitlines()
    if label.startswith('time-'):
        assert 'STATUS=OK' in lines and 'NVFP4 path=' not in log
        for l in lines:
            if '\tfwd\t' in l or '\trev\t' in l:
                p,rep,d,w,ms,_,_,ok=l.split()
                assert ok=='1'
                times[int(p),int(w),int(label[-1])].append(float(ms))
        print(label,'dispatch',dispatch)
        continue
    assert 'PLACEMENT token_embd.weight q8_0 CPU_Mapped' in log and 'PLACEMENT output.weight nvfp4 CUDA0' in log
    assert 'NVFP4 path=' in log
    regular=set()
    for width,calls,scales,device in re.findall(r'NVFP4 path=\w+ cols=(\d+) groups=1 calls=(\d+) scalar=(\d+) args=\d+ device=(\d+)',log):
        assert calls==scales==device
        if 5<=int(width)<=32: regular.add(int(width))
    bucket=groups[label.split('-')[0]]
    bucket['dispatch']+=dispatch
    observed=set()
    for line in lines[1:]:
        key,pre,mode,k,w,j,keep,b,a,z,same,delta=line.split()
        assert label=='off' or (same=='1' and a==z and float(delta)==0)
        bucket.update(rows=1,diff=int(same=='0'),greedy_diff=int(a!=z),wrong=int(b),rollbacks=int(j=='0' and w!=keep),wide_rows=int(int(w)>4))
        if int(w)>4: observed.add(int(w))
    if label.startswith('all-'):
        assert marked==set(range(5,33)) and dispatch==37*417
    if label.endswith('len2571'):
        assert regular=={11} and f'cols=11 groups=1 calls={411*len(set(l.split()[2] for l in lines[1:]))} ' in log
        regular.clear()
    assert (marked==observed and not regular) if enabled else regular==observed
for k,v in groups.items(): print(k,dict(v))
total=sum([groups[k] for k in ['all','wide','narrow']],Counter())
print('on excluding serial',dict(total),'floats',total['rows']*202048)
assert len(times)==66 and all(len(v)==12 for v in times.values())
for p in [512,2045,2571]:
    print('prefix',p,'width off on pct pair1-off pair1-on pair2-off pair2-on')
    for w in sorted({k[1] for k in times}):
        a,b=times[p,w,0],times[p,w,1]
        print(w,*(f'{v:.3f}' for v in (median(a),median(b),100*(median(b)/median(a)-1),median(a[:6]),median(b[:6]),median(a[6:]),median(b[6:]))))
