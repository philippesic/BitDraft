import json, sys, time, subprocess
from pathlib import Path

root = Path.cwd().parents[1]
sys.path.insert(0, str(root))
from bitdraft.runtime.server import (
    launch_server,
    request,
    port_number,
    completion_payload,
    native_counts,
)

binary = root / "artifacts/qwen4/runtime/build/bin/llama-server"
for d in map(int,sys.argv[1:]):
 for mode in ('clean','wall','kern'):
    out=Path('prof').resolve()/f'{d}{mode}'
    out.mkdir()
    a=json.loads(Path(f'batch1/1-{d}/argv.json').read_text())
    port=port_number()
    a[a.index('--port')+1]=str(port)
    if mode!='clean':
        lib=str(out.parent/'h.so')
        if mode=='kern':lib+=':'+str(out.parent/'libbitdraft_prof.so')
        a=['/usr/bin/env','LD_PRELOAD='+lib,f'PHASES={out}/times',f'BITDRAFT_PROF_OUT={out}/trace','BITDRAFT_PROF_KERNELS=1',*a]
    rows=[]
    with launch_server(a,binary.parent,out/'server.log',port):
        for k in ['warm','code','math','prose','code2']:
            ids=json.loads(Path('b1/0/'+k+'.json').read_text())['ids']
            p=completion_payload(ids,32 if k=='warm' else 128,8101)
            p.update(cache_prompt=False,ignore_eos=True)
            t=time.monotonic();r=request(port,'completion',p);w=time.monotonic()-t
            assert len(r['tokens'])==p['n_predict'] and r['timings']['cache_n']==0
            rows.append([w,r['tokens'],r['timings']])
            time.sleep(.08)
        (out/'mem').write_text(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True))
    (out/'res').write_text(json.dumps(rows))
    if mode=='clean':ref=rows
    print(d,mode,512/sum(x[0] for x in rows[1:]),[x[1]==y[1] and x[2].get('draft_n')==y[2].get('draft_n') for x,y in zip(rows,ref)],flush=True)
    if d==0:break
print("PROFILE_OK")
