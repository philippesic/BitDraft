import ast,os,sys,subprocess,json,time
from pathlib import Path
root=Path.cwd()
v=(root.parent/'verify').resolve()
model=next((root.parents[1]/'local-nvfp4/models').glob('*.gguf'))
assert model.stat().st_size==16358746144
out=Path(sys.argv[1])
out.mkdir()
start=time.monotonic()
cases={}
for k in ['code','math','prose','code2','long']:
    cases[k]=json.loads((root.parents[2]/'glimmer-pilot/dc_b1_sk8/0'/f'{k}.json').read_text())['ids']
for length in [2045,2571]:
    cases['len'+str(length)]=(cases['long']*2)[:length]
step=0
def budget():
    p=ast.literal_eval(subprocess.check_output(['python3','../../astra_remaining.py'],text=True))['primary']
    print('remaining',p)
    if p<10 or int(time.strftime('%H%M'))>=1020: sys.exit(3)
def run(label,mode,keys,arm=None,trace=True,cmd=None):
    global step
    budget()
    path=out/label
    path.mkdir()
    lib=(v/'stock/bin' if arm is None else root/'build/bin')
    env={k:val for k,val in os.environ.items() if not k.startswith('GGML_')}
    env.update(GGML_CUDA_DECODE_CONSISTENT='32',GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV='8',LD_LIBRARY_PATH=str(lib))
    env["LOGIT_DIR"]=str(path.resolve())
    if arm is not None: env['GGML_CUDA_NVFP4_EXACT']=str(arm)
    if trace: env.update(LD_PRELOAD=str((root.parent/'verify-nvfp4/trace.so').resolve()))
    prompts=''.join(f'{k} {len(cases[k])} 256 '+' '.join(map(str,cases[k]))+'\n' for k in keys)
    if cmd is None: cmd=[root/'exact',model,root/'refs',mode]
    with (path/'data').open('w') as stdout,(path/'log').open('w') as stderr:
        p=subprocess.Popen(cmd,env=env,stdout=stdout,stderr=stderr,stdin=subprocess.PIPE,text=True)
        try:
            for _ in range(100):
                libs=sorted({l.split()[-1] for l in Path(f'/proc/{p.pid}/maps').read_text().splitlines() if '/libggml' in l or '/libllama' in l})
                if len(libs)>=5: break
                time.sleep(.01)
            (path/'maps').write_text('\n'.join(libs)+'\n')
            assert len(libs)>=5 and all(Path(f).parent==lib for f in libs),libs
            p.communicate(prompts,timeout=160)
            assert p.returncode==0,(path,p.returncode)
        finally:
            if p.poll() is None: p.kill();p.wait()
    log=(path/'log').read_text()
    assert 'offloaded 53/53 layers to GPU' in log and 'bitdraft_dc_summary limit=32 split_kv_cap=8' in log
    if trace: assert 'NVFP4 path=' in log
    step+=1
    data=(path/'data').read_text().splitlines()[1:]
    if mode=='bench': assert 'STATUS=OK' in (path/'data').read_text()
    else:
        diffs=[l for l in data if l.split()[-2]!='1']
        print(label,len(data),len(diffs),diffs[:1])
        if sys.argv[2] in ('final','guarded') and arm==1: assert not diffs and data
    print('step='+str(step),path,round(time.monotonic()-start,2),next(l for l in log.splitlines() if l.startswith('bitdraft_dc_summary')))
if sys.argv[2]=='baseline':
    Path('refs').mkdir()
    for key in cases: run(key,'record',[key])
    run('control','wide',['code','len2045'])
exec(Path('pilots.py').read_text())
print('PILOT_FINISHED',round(time.monotonic()-start,2))
