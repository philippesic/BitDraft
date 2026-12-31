import ast,hashlib,json,os,subprocess,sys,time
from pathlib import Path
base=Path.cwd()
v=(base.parent/'verify').resolve()
lib=v/'stock/bin'
model=next((base.parents[1]/'local-nvfp4/models').glob('*.gguf'))
assert model.stat().st_size==16358746144
out=Path(sys.argv[1])
out.mkdir()
start=time.monotonic()
widths='1,2,3,4,5,6,7,8,12,16,32'
step=0
def budget():
    primary=ast.literal_eval(subprocess.check_output(['python3','../../astra_remaining.py'],text=True))['primary']
    print('remaining',primary)
    if primary<10: sys.exit(3)
def run(path,tile,cmd,prompts=None):
    global step
    path.mkdir()
    env={k:val for k,val in os.environ.items() if not k.startswith('GGML_')}
    env.update(GGML_CUDA_DECODE_CONSISTENT='32',GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV='8',GGML_CUDA_DC_TILE=str(tile),LD_LIBRARY_PATH=str(lib),LOGIT_DIR=str(path.resolve()))
    if prompts: env.update(LD_PRELOAD=str(base/'trace.so'))
    with (path/'time').open('w') as stdout,(path/'log').open('w') as stderr:
        p=subprocess.Popen(cmd,env=env,stdout=stdout,stderr=stderr,stdin=subprocess.PIPE,text=True)
        try:
            for _ in range(100):
                libs=sorted({l.split()[-1] for l in Path(f'/proc/{p.pid}/maps').read_text().splitlines() if '/libggml' in l or '/libllama' in l})
                if len(libs)>=5: break
                time.sleep(.01)
            (path/'maps').write_text('\n'.join(libs)+'\n')
            assert len(libs)>=5 and all(Path(f).parent==lib for f in libs),libs
            p.communicate(prompts,timeout=80)
            assert p.returncode==0,(path,p.returncode)
        finally:
            if p.poll() is None: p.kill();p.wait()
    log=(path/'log').read_text()
    assert 'offloaded 53/53 layers to GPU' in log and 'bitdraft_dc_summary limit=32 split_kv_cap=8' in log
    if not prompts: assert 'STATUS=OK' in (path/'time').read_text()
    step+=1
    print('step='+str(step),path,round(time.monotonic()-start,2),next(l for l in log.splitlines() if l.startswith('bitdraft_dc_summary')))
for pre in (512,64,2040):
    budget()
    for i,tile in enumerate((1,4,4,1)):
        path=out/f'p{pre}-{i}-{tile}'
        run(path,tile,[v/'bench',model,'--prefills',str(pre),'--widths',widths,'--fa','on','--repeats','6','--warmup','2','--ctx','4096'])
        for w in widths.split(','):
            data=(path/w).read_bytes()
            assert len(data)==4*202048*int(w)
            if i and data!=(out/f'p{pre}-0-1'/w).read_bytes(): print('DRIFT',path,w)
budget()
prompts=''
for key in ['code','math','prose','code2','long']:
    ids=json.loads((base.parents[2]/'glimmer-pilot/dc_b1_sk8/0'/f'{key}.json').read_text())['ids']
    prompts+=f'{key} {len(ids)} '+' '.join(map(str,ids))+'\n'
for tile in [1,4]:
    d=out/f'greedy-{tile}'
    run(d,tile,[base/'greedy',model,d/'logits'],prompts)
    with (d/'logits').open('rb') as f:
        (d/'hash').write_text(f'{os.fstat(f.fileno()).st_size} '+hashlib.file_digest(f,'sha256').hexdigest()+'\n')
    if tile==4 and (out/'greedy-1/hash').read_text()==(d/'hash').read_text():
        for t in (1,4): (out/f'greedy-{t}/logits').unlink()
print('PILOT_FINISHED',round(time.monotonic()-start,2))
