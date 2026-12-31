import ast, ctypes as C, hashlib, json, os, re, signal, statistics, subprocess, sys, threading, time
from pathlib import Path
from pins import here, build, native, pilot, target, draft, fixture, check
sys.path.insert(0,str(here.parents[2]))
from bitdraft.runtime.server import ready, request, port_number, completion_payload

class Proc(C.Structure):
    _fields_=[('pid',C.c_uint),('bytes',C.c_ulonglong),('gpu',C.c_uint),('compute',C.c_uint)]

nv = C.CDLL('libnvidia-ml.so.1')
dev = C.c_void_p()
def sample(pid):
    n = C.c_uint(32)
    rows = (Proc*32)()
    assert nv.nvmlDeviceGetComputeRunningProcesses_v3(dev,C.byref(n),rows)==0
    return next((x.bytes/1048576 for x in rows[:n.value] if x.pid==pid),0)

def budget():
    b = ast.literal_eval(subprocess.check_output(['python3',here.parent/'astra_remaining.py'],text=True))
    print(b,flush=True)
    assert b['primary']>=10

def environment(tag,debug):
    return {**os.environ, 'LD_LIBRARY_PATH':str(build),'BITDRAFT_PACK_TRACE':'1','BITDRAFT_PACK_W1WIDE':tag[-1] if tag.startswith('w') else '0','GGML_CUDA_DECODE_CONSISTENT':'32','GGML_SCHED_DEBUG':str(debug)}

def dispatch(log,tag):
    data = {}
    summary = re.findall('BITDRAFT_PACK_W1 summary (.*)',log)
    if tag.startswith('w'):
        assert 'DFlash W1A8 v2 admitted' in log and 'W1_M fused gate+up+swiglu+down_pack launched' in log
        assert len(summary)==1, summary
        data = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',summary[0])}
        assert data['mode']==int(tag[-1]) and data['max_n']==16
        for op in ['swiglu','down']:
            assert data[op+'_wide32']==0
            assert (data[op+'_wide16']>0)==(tag=='w2')
            if tag=='w0': assert data[op+'_narrow']>0
            elif 'server_run_i' in log: assert data[op+'_narrow'] < data[op+'_wide16']
            else: assert data[op+'_narrow']==0
    else:
        assert not summary and 'W1_M fused' not in log and 'W1A8 v2 admitted' not in log
    return data

def live(out,tag,observe=False):
    port=port_number()
    a=json.loads((pilot/('batch1/1-0' if tag=='t' else 'batch1/1-15')/'argv.json').read_text())
    a[0]=str(build/'llama-server')
    a[a.index('--port')+1]=str(port)
    a[a.index('-ub')+1]='128'
    a+=['-ot','.*=CUDA0','-lv','5']
    if tag!='t':
        a[a.index('-md')+1]=str(draft[tag[0]])
        a+=['-otd','.*=CUDA0']
    (out/'argv.json').write_text(json.dumps(a))
    reads=[]
    def poll():
        while not stop.is_set():
            reads.append((time.monotonic()-start,sample(proc.pid)))
            stop.wait(.005)
    hashes=[]
    counts=[]
    stop=threading.Event()
    start=time.monotonic()
    with (out/'server.log').open('xb') as f:
        env=environment(tag,1)
        if observe:
            env.update(LD_PRELOAD=str(here/'placement.so'),PLACEMENT=str(out/'placement.log'))
        proc=subprocess.Popen(a,env=env,stdout=f,stderr=f)
        thread=threading.Thread(target=poll,daemon=True)
        thread.start()
        try:
            while not ready(port):
                assert proc.poll() is None and time.monotonic()-start<55
                time.sleep(.05)
            maps=sorted({s.split()[-1] for s in Path(f'/proc/{proc.pid}/maps').read_text().splitlines() if '/libggml' in s or '/libllama' in s})
            assert len(maps)>=5 and all(Path(p).parent==build for p in maps)
            for name in ['warm','math']:
                ids=json.loads((pilot/f'b1/0/{name}.json').read_text())['ids']
                payload=completion_payload(ids,40,8101)
                payload.update(ignore_eos=True)
                response=request(port,'completion',payload,timeout=25)
                assert len(response['tokens'])==40 and response['timings']['cache_n']==0
                hashes.append(hashlib.sha256(json.dumps(response['tokens']).encode()).hexdigest())
                counts.append([len(ids),response['timings'].get('draft_n',0)])
                assert bool(counts[-1][1])==(tag!='t')
            time.sleep(.1)
            steady_start=time.monotonic()-start
            time.sleep(.35)
        finally:
            stop.set()
            thread.join()
            proc.terminate()
            try: proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            (out/'memory.json').write_text(json.dumps(reads))
    steady=[v for t,v in reads if t>steady_start]
    assert len(steady)>20 and min(steady)>11000
    rec=dict(pid=proc.pid,maps=maps,tag=tag,hashes=hashes,counts=counts,peak=max(v for t,v in reads),steady=statistics.median(steady),steady_range=[min(steady),max(steady)],samples=len(reads),max_gap_ms=max(1000*(b[0]-a[0]) for a,b in zip(reads,reads[1:])))
    print(rec,flush=True)
    log=(out/'server.log').read_text(errors='replace')
    rec['dispatch']=dispatch(log,tag)
    rec['splits']=re.findall(r'## SPLIT #\d+: (\w+)',log)
    return rec

if __name__=='__main__':
    job,mode,*tags=sys.argv[1:]
    out=here/job
    out.mkdir()
    budget()
    check()
    ram=int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1])//1024
    vram=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
    print('free MiB',ram,vram,flush=True)
    assert ram>8000 and vram>15500
    assert nv.nvmlInit_v2()==0 and nv.nvmlDeviceGetHandleByIndex_v2(0,C.byref(dev))==0
    for i,tag in enumerate(tags):
        sub=out/f'{i}-{tag}'
        sub.mkdir()
        print('start',tag,flush=True)
        if mode in ('live','observe'): rec=live(sub,tag,mode=='observe')
        else:
            from bench import bench
            rec=bench(sub,tag,mode,environment,dispatch)
        (sub/'result.json').write_text(json.dumps(rec,indent=2))
        print('step='+str(i+1),rec['dispatch'],flush=True)
        if i%4==3: budget()
    check()
    print('PROFILE_DONE')
