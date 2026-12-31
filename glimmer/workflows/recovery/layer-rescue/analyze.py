from pilot import *
from statistics import mean,median
from collections import defaultdict

def f32(x):
    return struct.unpack('<f',struct.pack('<f',float(x)))[0]

def read(folder):
    dispatch(folder)
    result=rows(folder)
    if natural(folder):
        expected=[(a,p) for _,(p,a) in result.values()]
        logged=re.findall(r'(\d+) accepted /\s*(\d+) generated',(folder/'server.log').read_text())
        assert expected==[(int(a),int(p)) for a,p in logged],(expected,logged)
    readout={}
    arrays=[struct.iter_unpack('<48f',(folder/(name+'.bin')).read_bytes()) for name in ('scores','unary')]
    for key,(rr,pair) in result.items():
        for i,(gold,cands,walk,draft,h) in rr.items():
            blocks=[]
            for arr in arrays:
                vals=next(arr)
                assert all(map(math.isfinite,vals))
                blocks.append([dict(zip(cands[z],vals[16*z:16*z+16],strict=True)) for z in range(3)])
            scores,unary=blocks
            for z in range(3):
                assert max(scores[z].values())==scores[z][draft[z]] and max(unary[z].values())>min(unary[z].values())
            readout[key,i]=gold,draft,h,scores,unary
    assert all(next(a,None) is None for a in arrays)
    return readout,{k:pair for k,(_,pair) in result.items()}

def control(folder,readout):
    old=P/'unary01'/folder.name
    rec=REC.iter_unpack((old/'stream.bin').read_bytes())
    arrays=[struct.iter_unpack('<48f',(old/(name+'.bin')).read_bytes()) for name in ('scores','unary')]
    for gold,draft,h,scores,unary in readout.values():
        r=next(rec)
        for arr,block in zip(arrays,[scores,unary]):
            vals=next(arr)
            for z in range(3):
                ids=r[6+33*z:22+33*z]
                assert block[z]==dict(zip(ids,vals[z*16:z*16+16],strict=True))
    assert next(rec,None) is None

def dense(folder):
    readout,_=read(folder)
    if folder.name in ['q','w']:control(folder,readout)
    lines=(folder/'rank.txt').read_text().splitlines()
    result={}
    for ((k,i),(gold,draft,h,scores,u)),ref,line in zip(readout.items(),reference(),lines,strict=True):
        fields=line.split()
        g,rank,ties=map(int,fields[:3])
        s,other,*values=map(f32,fields[3:])
        assert len(values)==32 and 1<=rank<=202048 and all(map(math.isfinite,[s,other,*values]))
        assert g==gold[0]==ref[2]
        assert (rank==1)==(s>=other)
        assert rank+ties>=17 or g in u[0]
        assert rank<=16 or g not in u[0]
        if g in u[0]:
            assert u[0][g]==s and 1+sum(x>s for x in u[0].values())==rank
        assert other==max(v for t,v in u[0].items() if t!=g)
        byid={}
        for tok,v in zip(ref[3:],values,strict=True):
            assert v==byid.setdefault(tok,v)==u[0].get(tok,v)
            if tok==g:assert s==v
            if tok not in u[0]: assert v<=min(u[0].values())
        if k=='warm' or i>=157: continue
        cov=[z in a for z,a in zip(gold,u,strict=True)]
        p=next((j for j,(z,a) in enumerate(zip(gold,draft,strict=True)) if z!=a),3)
        common=set(ref[3:19]) & set(ref[19:])
        fixed=set(byid)-{g}
        result[k,i]=dict(p=p,cov=sum(cov),firstcov=cov[0],first=p>0,triple=p==3,raw=rank==1,rank=rank,ties=ties,mrr=1/rank,
            margin=s-other,union=s-max(byid[t] for t in fixed),unionrank=1+sum(byid[t]>s for t in fixed),
            shared=(s-max(byid[t] for t in common-{g})) if g in common and len(common)>1 else None,
            covered=cov)
    assert len(result)==785
    return result,readout

def summarize(data,keys):
    base=data['w']
    q=data['q']
    sums={}
    ds={}
    print('n',len(keys))
    for tag,r in data.items():
        def seq(f):return [r[k][f] for k in keys]
        d=ds[tag]=[r[k]['p']-base[k]['p'] for k in keys]
        sums[tag]=sum(d)
        a=Counter({f:sum(seq(f)) for f in ('p','cov','firstcov','first','triple','raw','ties')})
        a.update(delta=sum(d),gain=sum(x for x in d if x>0),loss=-sum(x for x in d if x<0),longer=sum(x>0 for x in d),shorter=sum(x<0 for x in d),
            up=sum(r[k]['rank']<base[k]['rank'] for k in keys),down=sum(r[k]['rank']>base[k]['rank'] for k in keys))
        for k,delta in zip(keys,d):
            if delta:
                bad=base[k] if delta>0 else r[k]
                a['selection' if bad['covered'][bad['p']] else 'missing']+=delta
        print(tag,' '.join(f'{k}={v}' for k,v in a.items()))
        print('raw',tag,' '.join(f'{f}={mean(seq(f)):.6f}' for f in ('margin','union','unionrank','mrr','rank')),
          'medianDelta',round(median(r[k]['union']-base[k]['union'] for k in keys),5))
    pred=[sum(ds[t][j] for t in tags[2:]) for j in range(len(keys))]
    residual=[v-u for v,u in zip(ds['q'],pred)]
    print('actual',sums['q'],'sum',sum(pred),'residual',sum(residual),'positive',sum(x>0 for x in residual),'negative',sum(x<0 for x in residual),
        'sum_abs',sum(map(abs,residual)),'residual_by_anchor',dict(sorted(Counter(residual).items())))
    print('mean margins residual',*[round(mean(q[k][f]-base[k][f]-sum(data[t][k][f]-base[k][f] for t in tags[2:]) for k in keys),6) for f in ['margin','union']])
    return sums

def groups(data,keys):
    w,q=data['w'],data['q']
    groups={
        'shared':lambda k:w[k]['shared'] is not None,
        'first_selection_loss':lambda k:q[k]['first'] and not w[k]['first'] and w[k]['firstcov'],
        'first_selection_reverse':lambda k:w[k]['first'] and not q[k]['first'] and q[k]['firstcov'],
        'first_missing_loss':lambda k:q[k]['first'] and not w[k]['first'] and not w[k]['firstcov'],
        'first_any_loss':lambda k:q[k]['first'] and not w[k]['first'],
        'first_any_reverse':lambda k:w[k]['first'] and not q[k]['first'],
        'raw_both_right':lambda k:w[k]['raw'] and q[k]['raw'],
        'raw_q_only':lambda k:not w[k]['raw'] and q[k]['raw'],
        'raw_w_only':lambda k:w[k]['raw'] and not q[k]['raw'],
        'neither_raw':lambda k:not w[k]['raw'] and not q[k]['raw']}
    for name,test in groups.items():
        sel=[k for k in keys if test(k)]
        if not sel: continue
        print(name,len(sel))
        for tag,r in data.items():
            shared=[r[k]['shared'] for k in sel if r[k]['shared'] is not None]
            print(tag,'fixed %.5f full %.5f mrr %.5f'%(mean(r[k]['union'] for k in sel),mean(r[k]['margin'] for k in sel),mean(r[k]['mrr'] for k in sel)),
                'shared',len(shared),round(mean(shared),5) if shared else '-',
                'raw',sum(r[k]['raw'] for k in sel),'selected',sum(r[k]['first'] for k in sel),'prefix',sum(r[k]['p'] for k in sel))

def main(path,livepath=None):
    assert (D/'ids.bin').read_bytes()==b''.join(struct.pack('<35i',*r) for r in reference())
    data={}
    for tag in tags:
        data[tag],allrows=dense(D/path/tag)
        if livepath:
            naturalrows,pairs=read(D/livepath/tag)
            for ki,row in naturalrows.items():assert row==allrows[ki],(ki,tag)
            measured=[pairs[k] for k in b.KEYS[1:]]
            print('natural',tag,'proposed accepted',measured,tuple(map(sum,zip(*measured))),'matched blocks incl warmup',len(naturalrows),'measured',sum(k!='warm' for k,i in naturalrows))
    keys=list(data['w'])
    assert all(list(r)==keys for r in data.values())
    for t,expected in [('q',(1562,2182,405,641)),('w',(1104,1944,240,515))]:
        assert tuple(sum(r[f] for r in data[t].values()) for f in ('p','cov','triple','first'))==expected
    print('all')
    totals=summarize(data,keys)
    byprompt={}
    for prompt in b.KEYS[1:]:
        print('prompt',prompt)
        byprompt[prompt]=summarize(data,[k for k in keys if k[0]==prompt])
    for t in tags:
        print('drop one',t,[totals[t]-d[t] for d in byprompt.values()])
        print('phases',t,[sum(data[t][k]['p']-data['w'][k]['p'] for k in keys if k[1]%3==phase) for phase in range(3)])
        print('drop last',t,sum(data[t][k]['p']-data['w'][k]['p'] for k in keys if k[1]!=156))
        print('positions',t,[(sum(data[t][k]['p']>=p for k in keys),sum(data[t][k]['covered'][p-1] for k in keys)) for p in (1,2,3)])
        print('first gains losses',t,*[(sum(data[t][k][f] and not data['w'][k][f] for k in keys),sum(not data[t][k][f] and data['w'][k][f] for k in keys)) for f in ('raw','first','firstcov')])
    groups(data,keys)
    print('ANALYSIS_PASS')

if __name__=='__main__':main(*sys.argv[1:])
