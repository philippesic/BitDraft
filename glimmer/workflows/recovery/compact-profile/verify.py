import ast, json, re, sys, statistics as st
from pathlib import Path
from profile_run import dispatch
from pins import check
from check_placement import summarize

def load(job,tag):
    out=next(Path(job).glob('*-'+tag))
    file=out/'result.json'
    if file.exists():
        r=json.loads(file.read_text())
    else:
        assert job=='cp01' and tag=='w2'
        r=ast.literal_eval([s for s in Path('cp01.log').read_text().splitlines() if s.startswith("{'pid':")][-1])
        log=(out/'server.log').read_text()
        r['dispatch']=dispatch(log,tag)
        r['splits']=re.findall(r'## SPLIT #\d+: (\w+)',log)
    assert r['tag']==tag and set(r['splits'])=={'CUDA0'}
    return r

def canonical(d):
    return d['ids'],d['scores'],d['walk']

def live(job):
    rows={}
    for tag in ['t','q','w0','w2']:
        r=load(job,tag)
        rows[tag]=r
        out=next(Path(job).glob('*-'+tag))
        log=(out/'server.log').read_text()
        assert 'offloaded 53/53 layers to GPU' in log and 'CPU_Mapped' not in log
        assert ('offloaded 6/6 layers to GPU' in log)==(tag!='t')
        assert ('DFlash target features via device buffer' in log)==(tag!='t')
        assert 'token_embd.weight' in log and 'output.weight' in log
        assert r['dispatch']==dispatch(log,tag)
        reads=json.loads((out/'memory.json').read_text())
        assert len(reads)==r['samples'] and max(v for t,v in reads)==r['peak']
        assert {v for t,v in reads if t>reads[-1][0]-.30}=={r['steady']}
        if (out/'placement.log').exists(): summarize(out/'placement.log')
        print(job,tag,'peak/steady',r['peak'],r['steady'],'delta',r['peak']-rows['t']['peak'],r['steady']-rows['t']['steady'],len(r['splits']),'splits',r['samples'],'reads',round(r['max_gap_ms'],1),'max gap')
    assert rows['w0']['hashes']==rows['w2']['hashes']
    assert rows['w0']['counts']==rows['w2']['counts']
    for k in ['q','w0','w2']:
        print(k,'target match',[a==b for a,b in zip(rows['t']['hashes'],rows[k]['hashes'])])
    return rows

def parity():
    p={k:load('cp02',k) for k in ['q','w0','w2']}
    for key in ['hidden','logits']:
        assert p['w0'][key]==p['w2'][key] and p['w0'][key]!=p['q'][key]
    assert canonical(p['w0']['lattice'])==canonical(p['w2']['lattice'])
    print('full-output parity passed, raw lattice equality',p['w0']['lattice']['raw']==p['w2']['lattice']['raw'])
    return p

def wall(job,p):
    visits=[]
    for f in sorted(Path(job).glob('*/result.json'),key=lambda f:int(f.parent.name.split('-')[0])):
        r=json.loads(f.read_text())
        tag=r['tag']
        assert set(r['splits'])=={'CUDA0'}
        assert canonical(r['first'])==canonical(r['last'])==canonical(p[tag]['lattice'])
        assert r['dispatch']==dispatch((f.parent/'bench.log').read_text(),tag)
        visits.append(r)
        print(tag,len(r['us']),r['median'],round(r['mean'],2),r['dispatch'])
    assert len(visits)%3==0
    for i in range(0,len(visits),3):
        data={r['tag']:r['median'] for r in visits[i:i+3]}
        print('pair',i//3+1,'w0 vs q, w2 vs q, w2 vs w0 reduction %',*[round(100*(1-data[a]/data[b]),3) for a,b in [('w0','q'),('w2','q'),('w2','w0')]])
    print('median visit medians', {k:st.median(r['median'] for r in visits if r['tag']==k) for k in p})
if __name__=='__main__':
    check()
    a=live('cp01')
    p=parity()
    if len(sys.argv)>1:
        b=live(sys.argv[1])
        for k in a:
            assert a[k]['hashes']==b[k]['hashes'] and a[k]['counts']==b[k]['counts']
    for job in sys.argv[2:]: wall(job,p)
