from pathlib import Path
from collections import Counter,defaultdict
import statistics as stats
import sys,re
timings=defaultdict(list)
for d in map(Path,sys.argv[1:]):
    for f in sorted(d.glob('*/data')):
        path=f.parent
        log=(path/'log').read_text()
        assert 'offloaded 53/53 layers to GPU' in log and 'bitdraft_dc_summary' in log
        assert 'n_swa                 = 2048' in log
        raw=f.read_text().splitlines()
        if raw[0]=='# CONFIG':
            assert 'STATUS=OK' in raw
            for line in raw:
                if '\tfwd\t' in line or '\trev\t' in line:
                    pre,rep,direction,w,ms,_,_,ok=line.split()
                    assert ok=='1'
                    timings[int(pre),int(w),path.name.split('-')[-1]].append(float(ms))
            continue
        assert 'PLACEMENT token_embd.weight q8_0 CPU_Mapped'.lower() in log.lower()
        groups=defaultdict(list)
        for line in raw[1:]:
            key,prefix,mode,*nums,diff=line.split()
            groups[key,int(prefix),mode].append(tuple(map(int,nums))+(float(diff),))
        for (key,prefix,mode),rows in groups.items():
            pos=idx=0
            counts=Counter()
            rolled=poison=0
            while idx<len(rows):
                k,w,_,keep,*_=rows[idx]
                assert pos==k and 1<=keep<=w
                for j,row in enumerate(rows[idx:idx+w]):
                    assert row[:4]==(pos,w,j,keep)
                    if row[4]:
                        assert j>=keep
                        poison+=1
                pos+=keep
                idx+=w
                rolled+=int(w>keep)
                counts[w]+=1
            assert pos==256 and idx==len(rows)
            if mode=='mixed': assert set(counts)=={1,2,3,4} and rolled and poison==16
            bad=[r for r in rows if not r[7]]
            ids=[r for r in rows if r[5]!=r[6]]
            print(path,key,prefix,mode,'rows',idx,'rollback',rolled,'wrong',poison,'diff',len(bad),'greedyDiff',len(ids),'max',max(r[8] for r in rows),'first',bad[:1],ids[:1], 'widths',sorted(counts))
for k,v in sorted(timings.items()):
    print('ms',*k,len(v),round(stats.median(v),4),*[round(stats.median(v[i:i+6]),4) for i in range(0,len(v),6)])
