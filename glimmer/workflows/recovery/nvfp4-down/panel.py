import ast, datetime as dt, os, re, signal, subprocess, sys, threading, time
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo

assert __debug__
D=Path(__file__).resolve().parent
R=D.parent
L=R/'hunts/nvfp4-live'
C=R/'compact-down'
LIB=L/'build/bin'
WIT=[L/'witness.so',R/'layer-rescue/witness.so']
sys.path.insert(0,str(L))
import run as live
from run import keys, load, save, check, headroom
from bitdraft.runtime.server import process_runtime_env
REF=L/'nvl02/0b'
OLDW=L/'nvl02/3'
DOWN=C/'w1a8-down-Q4_K.gguf'
ARMS=['target','w1','down']
TZ=ZoneInfo('America/Los_Angeles')
END=dt.datetime(2026,12,31,5,50,tzinfo=TZ).timestamp()
SCOPE=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')

def budget(seconds=40):
    v=subprocess.check_output(['timeout','8','python3',R/'astra_remaining.py'],text=True)
    print(dt.datetime.now(TZ).isoformat(),v.strip(),flush=True)
    assert ast.literal_eval(v)['primary']>=10 and time.time()+seconds<END,'HANDOFF'

def scope():
    data={k:(SCOPE/k).read_text().strip() for k in ('memory.current','memory.peak','memory.max','memory.swap.max','memory.events')}
    assert int(data['memory.max'])<=12<<30 and int(data['memory.swap.max'])==0 and len(os.sched_getaffinity(0))<=3
    assert not re.search(r'^oom\w* [1-9]',data['memory.events'],re.M)
    return data

def command(arm,port,probe):
    assert arm in ARMS
    draft=arm!='target'
    args=live.command(LIB,port,3 if draft else 0,False,False)
    old=load((OLDW if draft else REF)/'argv.json')
    old[old.index('--port')+1]=str(port)
    assert args==old
    args[args.index('-t')+1]='3'
    args.extend('-tb 3 -td 3 -tbd 3 --threads-http 2'.split())
    if arm=='down': args[args.index('-md')+1]=str(DOWN)
    private=C/('probe' if probe else 'lib')
    args[1:1]=['OMP_NUM_THREADS=1',f'LD_LIBRARY_PATH={private}:{LIB}']
    if probe: args.insert(1,'LD_PRELOAD='+':'.join(map(str,WIT)))
    else: args.remove('BITDRAFT_PACK_TRACE=1')
    return args

def idle_check(free):
    for _ in range(6):
        device,used,util=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        idle=min(free() for _ in range(3))
        assert 'RTX 5080' in device and int(used)<1024 and not clients and idle>=15565,(device,used,clients,idle)
        if int(util)<10: return idle
        time.sleep(1)
    raise RuntimeError('busy')

def estimate(arm,history,idle):
    cost=dict(target=14582.06,w1=15378.06,down=15434.06)
    for row in history:
        cost[row['arm']]=max(cost[row['arm']],row['idle']-row['minimum'])
    if arm!='target':
        assert min(x['minimum'] for x in history if x['arm']=='target')>=960
        cost['w1']=max(cost['w1'],cost['target']+796)
    if arm=='down':
        assert any(x['arm']=='w1' for x in history)
        cost['down']=max(cost['down'],cost['w1']+56)
    expected=round(idle-cost[arm]-8,2)
    print(arm,'idle',idle,'conservative expected free',expected,flush=True)
    assert expected>=128,'unsafe'
    return expected

def monitor(folder,free,stop):
    try:
        with (folder/'memory.tsv').open('x',buffering=1) as fp:
            while not stop.is_set():
                mib=free()
                print(time.monotonic(),mib,file=fp)
                if mib<128 or time.time()>=END: raise RuntimeError(mib)
                stop.wait(.025)
    except BaseException as exc:
        print('guard stop',repr(exc),flush=True)
        os.kill(os.getpid(),signal.SIGINT)

def paths(folder,arm,probe):
    maps=(folder/'library-maps.txt').read_text()
    mapped={Path(s.split()[-1]) for s in maps.splitlines() if '/' in s}
    private=C/('probe' if probe else 'lib')/'libllama.so.1'
    libs={p for p in mapped if re.match(r'lib(ggml|llama|mtmd).*\.so',p.name)}
    assert {p for p in libs if p.parent!=LIB}=={private},libs
    assert {p.name.split('.so')[0] for p in libs}>={'libggml','libggml-base','libggml-cpu','libggml-cuda','libllama','libllama-server-impl','libllama-common'}
    assert LIB/'llama-server' in mapped and {p for p in mapped if p.name=='witness.so'}==(set(WIT) if probe else set())
    assert {p for p in mapped if p.suffix=='.gguf'}=={live.target}|({'w1':{live.draft},'down':{DOWN}}.get(arm,set()))
    args=load(folder/'argv.json')
    assert args==command(arm,int(args[args.index('--port')+1]),probe)
    assert load(folder/'env.json')==dict(x.split('=',1) for x in args if x.startswith(('BITDRAFT_','GGML_')))

def counters(folder,key):
    return {k:int(float(v)) for k,v in re.findall(r'^llamacpp:(\S+_total(?:\{position="\d+"\})?) (\S+)$',(folder/(key+'.metrics')).read_text(),re.M)}

def validate(row,key,arm,ref):
    counts=check(row,key,0 if arm=='target' else 3,ref)
    check(row,key,0 if arm=='target' else 3,REF)
    r=row['response']
    assert len(r['tokens'])==(32 if key=='warm' else 160) and r['stop_type']=='limit' and r['stop'] is True
    if arm=='w1':
        assert counts==live.native_counts(load(OLDW/(key+'.json'))['response'],True)
    return counts

def dispatch(folder,arm,probe):
    paths(folder,arm,probe)
    draft=arm!='target'
    log=(folder/'server.log').read_text()
    assert load(folder/'release.json')==dict(returncode=0,reaped=True)
    assert not re.search('failed to allocate|CUDA error|out of memory|live_exact width=',log,re.I)
    for s in ('offloaded 53/53 layers to GPU','CPU_Mapped model buffer size =  1362.69 MiB','CUDA0 model buffer size = 14225.73 MiB','bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off dc_w1ax=0','n_slots = 1, n_ctx_slot = 512','n_threads = 3','context checkpoints enabled',str(live.target)):
        assert s in log,s
    for arg in ('n_batch','n_ubatch'):
        assert re.findall(r'llama_context: '+arg+r' += (\d+)',log)==['64']*(1+int(draft))
    checkpoints=lambda text:re.findall(r'created context checkpoint .*?n_tokens = (\d+)',text)
    assert len(checkpoints(log))==10 and checkpoints(log)==checkpoints((REF/'server.log').read_text())
    assert ('draft-dflash2' in log)==draft and ('DFlash W1A8 v2 admitted' in log)==draft
    if draft:
        profile='dflash2_ffn15' if arm=='w1' else 'dflash2_ffn14_q4k_down'
        for s in ('offloaded 6/6 layers to GPU','CPU_Mapped model buffer size =   197.31 MiB','n_max=3,','DFlash target features via device buffer','profile='+profile, str(live.draft if arm=='w1' else DOWN)):
            assert s in log,s
        for key in ['logit_scale','final_logit_softcapping']:
            assert re.search(r'dflash\.'+key+r' f32 += 0\.000000',log)
        size=float(re.findall(r'CUDA0 model buffer size = +([\d.]+) MiB',log)[1])
        assert abs(size-(757.41 if arm=='w1' else 812.74))<0.1,size
    assert ('BITDRAFT_PACK_W1 summary' in log)==(draft and probe)
    dc,=re.findall(r'^bitdraft_dc_summary .*$',log,re.M)
    assert re.search(r'fusion_off=[1-9]',dc)
    got=Counter(re.findall(r'RESCUE (\S+) (\S+)',log))
    expected=set()
    if probe:
        roles={'target','draft'} if draft else {'target'}
        heads=re.findall(r'live_graph (\w+) output.weight nvfp4 CUDA0 w=(0x\w+) scale=(0x\w+) width=(\d+)',log)
        cuda=re.findall(r'live_cuda_head width=\d+ w=(0x\w+) scale=(0x\w+)',log)
        assert {r for r,*_ in heads}==roles and len(set(cuda))==1 and {(w,s) for _,w,s,_ in heads}==set(cuda)
        tables=re.findall(r'live_graph (\w+) token_embd.weight q8_0 CPU_Mapped w=(0x\w+)',log)
        assert {r for r,_ in tables}==roles and len({w for _,w in tables})==1
        calls=re.findall(r'NVFP4 path=(\w+) cols=(\d+) groups=1 calls=(\d+) scalar=(\d+) args=\d+ device=(\d+)',log)
        assert calls and all(n==s==g for p,w,n,s,g in calls)
        assert any(p=='mmvq' and int(w)==(4 if draft else 1) for p,w,*_ in calls)
        if draft:
            assert re.search(r'pack_tiled=[1-9]\d* max_n=4\b',log)
            for sel in ('successor','predecessor'): assert f'live_graph draft selector_{sel}.weight bf16 CPU_Mapped' in log
            assert 'live_graph draft fc.weight q4_K CUDA0' in log and any(r=='draft' and n=='4' for r,w,s,n in heads)
            for i in range(5):
                for p in ('gate','up','down'):
                    q=arm=='down' and i==4 and p=='down'
                    expected.add(('Q4_K' if q else 'W1A8',f'blk.{i}.ffn_{p}.'+('weight' if q else 'w1a1_packed')))
        print('dispatch',arm,Counter(k for k,n in got),'each',set(got.values()),calls,flush=True)
    assert set(got)==expected and len(set(got.values()))<=1,(got,expected-set(got))
    return log,dc

def rows(folder,arm,ref,log,prior):
    pid=load(folder/'server-owner.json')['pid']
    prev=counters(folder,'init')
    data={}
    pairs=[]
    for key in keys:
        row=load(folder/(key+'.json'))
        c=validate(row,key,arm,ref)
        t=row['response']['timings']
        curr=counters(folder,key)
        delta={k:v-prev.get(k,0) for k,v in curr.items()}
        prev=curr
        p,a=c['proposed'],c['accepted']
        for name,value in [('prompt_tokens_total',len(row['ids'])),('tokens_predicted_total',t['predicted_n']),('spec_decode_num_draft_tokens_total',p),('spec_decode_num_accepted_tokens_total',a)]:
            assert delta[name]==value
        assert all(curr[k]==0 for k in ('kv_preemptions_total','kv_preempted_tokens_total','prompt_tokens_cached_total'))
        n=delta['spec_decode_num_drafts_total']
        pos=[delta[f'spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}}'] for i in range(3)] if p else [0,0,0]
        assert n<=p<=n*3 and sum(pos)==a and n>=pos[0]>=pos[1]>=pos[2]
        assert prior.setdefault((arm,key),(a,p,n,pos))==(a,p,n,pos)
        if p: pairs.append((a,p))
        proc,mib=map(int,(folder/(key+'.gpu')).read_text().strip().split(','))
        assert proc==pid and mib>0
        assert row['wall']*1000>=t['prompt_ms']+t['predicted_ms']>0
        data[key]=dict(wall=row['wall'],prefill=t['prompt_ms']/1000,decode=t['predicted_ms']/1000,inputs=len(row['ids']),tokens=t['predicted_n'],accepted=a,proposed=p,rounds=n,first=pos[0],second=pos[1],third=pos[2],mib=mib)
    assert pairs==[(int(a),int(p)) for a,p in re.findall(r'(\d+) accepted /\s*(\d+) generated',log)]
    totals={k:sum(data[key][k] for key in keys[1:]) for k in data['warm'] if k!='mib'}
    assert totals['tokens']==640 and totals['inputs']==709
    totals['tps']=640/totals['wall']
    return data,totals

def launch(folder,arm,probe,history,ref,step):
    budget()
    free=live.memory()
    idle=idle_check(free)
    estimate(arm,history,idle)
    folder.mkdir()
    save(folder/'idle.json',idle)
    port=live.port_number()
    args=command(arm,port,probe)
    save(folder/'argv.json',args)
    stop=threading.Event()
    watch=threading.Thread(target=monitor,args=(folder,free,stop))
    watch.start()
    try:
        with live.launch_server(args,LIB,folder/'server.log',port,startup_timeout=40):
            pid=load(folder/'server-owner.json')['pid']
            assert os.sched_getaffinity(pid)<=os.sched_getaffinity(0)
            save(folder/'env.json',process_runtime_env(pid))
            paths(folder,arm,probe)
            live.stats(folder,'init',port)
            for j,key in enumerate(keys,1):
                ids=load(live.pilot/(key+'.json'))['ids']
                payload=live.completion_payload(ids,32 if key=='warm' else 160,8101)
                start=time.perf_counter()
                response=live.request(port,'completion',payload,timeout=32)
                row=dict(wall=time.perf_counter()-start,ids=ids,response=response)
                save(folder/(key+'.json'),row)
                live.stats(folder,key,port)
                c=validate(row,key,arm,ref)
                print(f'step={step+j}',folder.name,key,c,round(row['wall'],5),free(),flush=True)
    finally:
        stop.set()
        watch.join()
        save(folder/'scope.json',scope())

def panel(out,run):
    if run:
        budget(300)
        print(scope(),flush=True)
        assert not any(k.startswith(('FM_','RESCUE_')) for k in os.environ)
        out.mkdir()
    history=[]
    prior={}
    controls={}
    ref=out/'probe-target'
    for i,arm in enumerate(ARMS+ARMS+ARMS[::-1]):
        probe=i<3
        folder=out/(('probe' if probe else 'forward' if i<6 else 'reverse')+'-'+arm)
        if run: launch(folder,arm,probe,history,ref,i*5)
        log,dc=dispatch(folder,arm,probe)
        assert controls.setdefault(arm,dc)==dc
        data,total=rows(folder,arm,ref,log,prior)
        idle=load(folder/'idle.json')
        minimum=headroom(folder)
        expected=estimate(arm,history,idle)
        assert minimum>=128 and idle>=15565
        item=dict(folder=folder.name,arm=arm,idle=idle,minimum=minimum,expected=expected,dc=dc,data=data,total=total)
        print(folder.name,total,'minimum free',minimum,load(folder/'scope.json'),flush=True)
        history.append(item)
        if i%3==2 and run: budget()
    for result in history:
        for key in keys:
            check(load(out/result['folder']/(key+'.json')),key,0 if result['arm']=='target' else 3,out/'forward-target')
            check(load(out/result['folder']/(key+'.json')),key,0 if result['arm']=='target' else 3,out/'reverse-target')
    if run: save(out/'results.json',history)
    else: assert history==load(out/'results.json')
    print('NV_DOWN_VERIFIED',flush=True)

if __name__=='__main__':
    mode,out=sys.argv[1:]
    assert mode in ('run','audit') and re.fullmatch(r'panel\d+',out)
    panel(D/out,mode=='run')
