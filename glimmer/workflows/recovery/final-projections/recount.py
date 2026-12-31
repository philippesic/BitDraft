import json,struct,sys,re
from pathlib import Path
from statistics import mean
D=Path(__file__).resolve().parent
L=D.parent/'layer-rescue'
keys=['code','prose','math','code2','long']
def recount(root,tag):
    m={}
    base=L/'dense02'/'q' if tag=='q' else D/root/tag
    buf=(base/'stream.bin').read_bytes()
    ranks=(base/'rank.txt').read_text().splitlines()
    assert len(buf)==820*424
    logs=(base/'server.log').read_text()
    calls=re.findall(r'RESCUE (Q4_K|W1A8) blk\.(\d).ffn_(\w+)\.',logs)
    assert len(calls)>0
    for quant,j,p in calls:
        assert (quant=='Q4_K')==(tag=='q' or j=='4' and p[0] in tag)
    assert len(set(calls))==15
    for j,name in enumerate(keys):
        target=json.loads((D.parent/'raw-head-live/rawlive01/01-target'/(name+'.json')).read_text())
        output=json.loads((base/(name+'.json')).read_text())
        gold=target['response']['tokens']
        assert output['ids']==target['ids'] and output['response']['tokens']==gold
        for i in range(157):
            idx=30+158*j+i
            start=idx*424
            pos,tok,cap,mode,width=struct.unpack_from('<5i',buf,start)
            assert (pos,tok,cap,mode,width)==(len(target['ids'])+i,gold[i],158-i,1,6656)
            draft=struct.unpack_from('<i128xi128xi',buf,start+20)
            n=0
            for choice,truth in zip(draft,gold[i+1:i+4],strict=True):
                if choice!=truth:break
                n+=1
            g,r=map(int,ranks[idx].split()[:2])
            assert g==gold[i+1]
            m[name,i]=(n,r)
    return m
data={t:recount(sys.argv[1],t) for t in ('w','g','u','d','gu','gd','ud','gud','q')}
report=Path(sys.argv[2]).read_text().split('\ntotal\n')[1]
for name in ['total']+keys:
    if name!='total':report=report.split('\n'+name+'\n')[1]
    rows=dict(line.split(' ',1) for line in report.splitlines()[:9])
    for t,x in data.items():
        r=json.loads(rows[t])
        subset=[k for k in x if name=='total' or name==k[0]]
        d=[x[k][0]-data['w'][k][0] for k in subset]
        rank=[x[k][1]-data['w'][k][1] for k in subset]
        assert r['net']==sum(d) and r['gain']==sum(max(a,0) for a in d) and r['loss']==-sum(min(a,0) for a in d)
        assert r['prefix']==sum(x[k][0] for k in subset)
        assert r['rank_better_worse']==[sum(a<0 for a in rank),sum(a>0 for a in rank)]
        assert r['mrr']==mean(1/x[k][1] for k in subset)
    print('independent recount',name,len(subset),'x',len(data))
print('RECOUNT_PASS')
