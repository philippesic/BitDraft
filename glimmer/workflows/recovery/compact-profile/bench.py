import hashlib, os, re, statistics, subprocess, struct
import numpy as np
from pins import here, build, draft, target, fixture, digest
def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()
def lattice(x):
    assert np.isfinite(x).all() and not x[0].any()
    ids=x[1:,:16].astype(np.int32)
    assert (ids==x[1:,:16]).all() and (ids>=0).all() and (ids<202048).all()
    order=ids.argsort(axis=1)
    sorted_ids=np.take_along_axis(ids,order,axis=1)
    assert (np.diff(sorted_ids,axis=1)>0).all()
    scores=x[1:,16:272].reshape(15,16,16)
    idx=0
    greedy=[]
    aligned=[]
    for pos in range(15):
        idx=scores[pos,idx].argmax()
        greedy.append(ids[pos,idx])
        prev=order[pos-1] if pos else np.arange(16)
        aligned.append(scores[pos][np.ix_(prev,order[pos])])
    return dict(raw=sha(x),ids=sha(sorted_ids),scores=sha(np.array(aligned)),walk=sha(np.array(greedy)))
def bench(out,tag,mode,environment,dispatch):
    reps=0 if mode=='parity' else int(mode)
    env=environment(tag,2 if not reps else 1)
    env['REPEATS']=str(reps)
    fd=os.memfd_create('selector')
    with os.fdopen(fd,'rb') as f,(out/'bench.log').open('xb') as log:
        cmd=[here/'bench','--run-parity',draft[tag[0]],target,fixture,f'/proc/self/fd/{fd}','--ngl','99','--fa','on']
        run=subprocess.run(cmd,env=env,pass_fds=(fd,),check=True,stdout=subprocess.PIPE,stderr=log,timeout=45)
        log.write(b'\n'+run.stdout)
        f.seek(0)
        raw=f.read()
    log=(out/'bench.log').read_text(errors='replace')
    rec=dict(tag=tag,exe=digest(here/'bench'),dispatch=dispatch(log,tag),splits=re.findall(r'## SPLIT #\d+: (\w+)',log))
    if not reps:
        assert 'PARITY_RUN_OK' in log and struct.unpack('<Iiiii',raw[:20])==(0x4F324644,16,6656,202048,1)
        h,l,x=np.split(np.frombuffer(raw,dtype='<f4',offset=20),[16*6656,16*(6656+202048)])
        assert np.isfinite(h).all() and np.isfinite(l).all()
        rec.update(hidden=sha(h),logits=sha(l),lattice=lattice(x.reshape(16,6656)))
        print(tag,'parity',rec['lattice'])
    else:
        a,b=np.frombuffer(raw,dtype='<f4').reshape(2,16,6656)
        first,last=lattice(a),lattice(b)
        times=[float(x) for x in re.findall('^us ([0-9.]+)$',log,re.M)]
        assert len(times)==reps and 'DECODE_OK' in log
        rec.update(first=first,last=last,us=times,median=statistics.median(times),mean=statistics.mean(times))
        print(tag,'median',rec['median'],'mean',rec['mean'],'same',first==last)
    return rec
