import json, re, sys
from pathlib import Path
from collections import Counter
out=Path(sys.argv[1])
keys=['warm','code','prose','math','code2']
read=lambda f:json.loads(f.read_text())
totals=read(out/'results.json')
baseline=Path('../hunts/nvfp4-live/nvl02/0b')
for row in totals:
    f=out/row['folder']
    log=(f/'server.log').read_text()
    draft=row['arm']!='target'
    assert len(re.findall('flash_attn += enabled',log))==1+int(draft)
    assert re.findall('CUDA0 KV buffer size = +([0-9.]+) MiB',log)==['6.50','19.50']+(['10.00'] if draft else [])
    assert re.findall('new prompt, .*task.n_tokens = (\\d+)',log)==['160','178','177','179','175']
    entries=re.findall(r'(prompt )?eval time =\s*([\d.]+) ms /\s*(\d+) tokens',log)
    assert len(entries)==10
    overhead=[]
    for i,k in enumerate(keys):
        raw=read(f/(k+'.json'))
        r=raw['response']
        ref=read(baseline/(k+'.json'))['response']
        for field in ('prompt','tokens','content','stopping_word','stop_type','stop'):
            assert r[field]==ref[field]
        timing=r['timings']
        for j,field in enumerate(('prompt','predicted')):
            tag,ms,n=entries[2*i+j]
            assert bool(tag)==(j==0) and int(n)==timing[field+'_n']
            assert abs(float(ms)-timing[field+'_ms'])<.006
        if i: overhead.append(raw['wall']*1000-timing['prompt_ms']-timing['predicted_ms'])
    if f.name.startswith('probe'):
        widths={int(w):int(n) for w,n in re.findall('NVFP4 path=mmq cols=(\\d+) groups=1 calls=(\\d+)',log)}
        assert widths=={32:411,47:411,49:411,50:411,51:411,60:2055,64:2055}
        print(f.name,Counter(re.findall(r'RESCUE (\S+) ',log)),widths)
    samples=[list(map(float,l.split())) for l in (f/'memory.tsv').read_text().splitlines()]
    print(f.name,'HTTP residual ms',[round(x,3) for x in overhead],'NVML samples',len(samples),'max gap ms',round(1000*max(b[0]-a[0] for a,b in zip(samples,samples[1:])),2))
print('RECOUNT OK')
