from pathlib import Path
from collections import defaultdict
from statistics import median
import sys, re, csv
import numpy as np
out=Path(sys.argv[1])
widths=[1,2,3,4,5,6,7,8,12,16,32]
arms=[1,4,4,1]
vocab=202048
total=0
free=[]
for d in out.glob('*-*'):
    log=(d/'log').read_text()
    assert 'mmvq=0(w>1:0) mmvf=0(w>1:0)' in log and 'dc_tile width=' not in log
    assert 'bitdraft_dc dispatch=fa-split' in log and 'bitdraft_dc dispatch=fa-vec' in log
    assert 'offloaded 53/53 layers to GPU' in log and '14225.73 MiB' in log and '1362.69 MiB' in log
    assert 'type nvfp4:  417 tensors' in log
    maps=(d/'maps').read_text().splitlines()
    assert len(maps)==5 and all(Path(lib).parent==Path('../verify/stock/bin').resolve() for lib in maps)
for p in [64,512,2040]:
    samples=defaultdict(list)
    ref={}
    for i,t in enumerate(arms):
        d=out/f'p{p}-{i}-{t}'
        s=(d/'time').read_text()
        log=(d/'log').read_text()
        assert 'offloaded 53/53 layers to GPU' in log
        assert 'bitdraft_dc_summary limit=32 split_kv_cap=8' in log
        assert 'flash_attn=enabled' in s and 'n_ctx_actual=4096' in s and 'STATUS=OK' in s
        free.append(float(re.search('gpu_vram_free_after_ctx_mib=(.*)',s)[1]))
        print(d.name,*[l for l in log.splitlines() if l.startswith(('bitdraft_dc_summary','dc_tile '))])
        for row in s.split('# SAMPLES\n')[1].split('\n\n')[0].splitlines()[1:]:
            pref,rd,order,w,ms,_,_,valid=row.split()
            assert int(pref)==p and valid=='1' and order==['fwd','rev'][int(rd)%2]
            samples[int(w),i].append(float(ms))
        for w in widths:
            z=np.fromfile(d/str(w),dtype=np.float32).reshape(w,vocab)
            assert np.isfinite(z).all()
            assert len(samples[w,i])==6
            if i==0: ref[w]=z
            else:
                assert z.tobytes()==ref[w].tobytes(),(p,w,i)
                total+=z.size
    print('prefix width pooled1 pooled4 percent_change_ms AB1 AB4 BA4 BA1 maxDiffFirstVsSerial top1FirstEqual maxDiffOverlapVs4')
    for w in widths:
        a,b,c,d=[samples[w,i] for i in range(4)]
        x,y=median(a+d),median(b+c)
        print(p,w,f'{x:.3f} {y:.3f} {100*(y/x-1):+.2f}',*(f'{median(k):.3f}' for k in [a,b,c,d]),abs(ref[w][0]-ref[1][0]).max(),int(ref[w][0].argmax()==ref[1][0].argmax()),abs(ref[w][:4]-ref[4][:w]).max())
print('exact comparisons in floats',total,'min/max free after ctx',min(free),max(free))
assert (out/'greedy-4/hash').exists()
for name in ['hash','time']:
    assert (out/'greedy-1'/name).read_bytes()==(out/'greedy-4'/name).read_bytes()
for t in [1,4]:
    d=out/f'greedy-{t}'
    print(d,(d/'hash').read_text().strip())
    lines=(d/'log').read_text().splitlines()
    trace=[l for l in lines if l.startswith('NVFP4 path=')]
    assert 'PLACEMENT token_embd.weight q8_0 CPU_Mapped' in lines
    assert 'PLACEMENT output.weight nvfp4 CUDA0' in lines
    assert trace
    if t==1: baseline=trace
    else: assert baseline==trace
    paths={}
    for line in lines:
        if line.startswith(('NVFP4 path=','PLACEMENT','bitdraft_dc_summary','dc_tile ')): print(line)
    for l in trace:
        fields=dict(v.split('=') for v in l.split()[1:])
        assert fields['calls']==fields['scalar']==fields['device']
        assert fields['groups']=='1'
        w=int(fields['cols'])
        if 2<=w<=32:
            assert w not in paths and int(fields['calls'])==417*5
            paths[w]=fields['path']
    assert sorted(paths)==widths[1:]
with (out/'greedy-1/time').open() as f:
    rows=list(csv.DictReader(f,delimiter=' '))
assert len(set(r['prompt'] for r in rows))==5 and len(rows)==480
for prompt in set(r['prompt'] for r in rows):
    sub=[r for r in rows if r['prompt']==prompt]
    assert [int(r['index']) for r in sub]==list(range(1,97))
    assert [int(r['width']) for r in sub]==[w for w in (4,2,3,5,6,7,8,12,16,32,1) for _ in range(w)]
    assert all((r['exact']=='1')==(int(r['index'])<=9) for r in sub)
for col in ['prompt','width']:
    groups=defaultdict(list)
    for r in rows: groups[r[col]].append(r)
    groups['all']=rows
    print(col,'total idmatches exactRows firstDeviation(0based,w,row,serial,mixed) maxAbs')
    for key,subset in groups.items():
        fail=[r for r in subset if r['serial_id']!=r['mixed_id']]
        print(key,len(subset),len(subset)-len(fail),sum(int(r['exact']) for r in subset),[fail[0][k] for k in ['index','width','row','serial_id','mixed_id']] if fail else '-',max(float(r['max_abs']) for r in subset))
