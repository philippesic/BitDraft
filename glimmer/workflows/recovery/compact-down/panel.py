import ast, datetime as dt, json, math, os, re, subprocess, sys, time
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo
D=Path(__file__).resolve().parent
R=D.parent
L=R/'layer-rescue'
sys.path.insert(0,str(R/'raw-head-live'))
import live
from live import b, save
assert __debug__
ARMS={'target':'target','w1':'raw4','down':'raw4','ud':'raw4','hybrid':'raw4','matched':'matched'}
TAGS={'w1':'w','down':'d','ud':'ud','hybrid':'gud'}
FILES={'w1':live.RAW/'w1a8-Q4_K.gguf','down':D/'w1a8-down-Q4_K.gguf','ud':D/'w1a8-up_down-Q4_K.gguf','hybrid':R/'compact-hybrid/w1a8-last-Q4_K.gguf','matched':live.RAW/'matched-Q4_K.gguf'}
OLD=live.D/'rawlive01'
REF=OLD/'01-target'
def guard(seconds=45,idle=True):
    v=subprocess.check_output(['timeout','8','python3',R/'astra_remaining.py'],text=True)
    now=dt.datetime.now(ZoneInfo('America/Los_Angeles'))
    print(now.isoformat(),v.strip(),flush=True)
    assert ast.literal_eval(v)['primary']>=10,'HANDOFF'
    assert now+dt.timedelta(seconds=seconds)<dt.datetime(2026,12,31,5,50,tzinfo=now.tzinfo)
    assert int(subprocess.check_output(['du','-sb',D]).split()[0]) < 5<<30
    if not idle: return
    for _ in range(5):
        gpu,used,util=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        assert not b.memory().strip() and 'RTX 5080' in gpu and int(used)<1024,(gpu,used,util)
        if int(util)<10:
            print('idle',gpu,used,util,flush=True)
            return
        time.sleep(1)
    raise RuntimeError('GPU busy')
def argv(arm,port,probe):
    args=live.argv(ARMS[arm],port)
    ref=b.read(OLD/{'target':'01-target','matched':'03-matched'}.get(arm,'05-raw4')/'argv.json')
    ref[ref.index('--port')+1]=str(port)
    assert args==ref
    if arm in FILES: args[args.index('-md')+1]=str(FILES[arm])
    assert args[args.index('--cache-ram')+1]=='0' and 'GGML_CUDA_DECODE_CONSISTENT=32' in args
    if 'BITDRAFT_PACK_W1WIDE=2' in args: args[args.index('BITDRAFT_PACK_W1WIDE=2')]='BITDRAFT_PACK_W1WIDE=0'
    if not probe: args.remove('BITDRAFT_PACK_TRACE=1')
    lib=D/('probe' if probe else 'lib')
    args.insert(1,f'LD_LIBRARY_PATH={lib}:{b.LIB}')
    if probe: args.insert(1,'LD_PRELOAD='+str(L/'witness.so'))
    return args+'-t 4 -tb 4 -td 4 -tbd 4 --threads-http 2'.split()
def verify(row,k,arm):
    pair=b.verify_result(row,k,live.ARMS[ARMS[arm]][0],{})
    r=row['response']
    assert r['stop_type']=='limit' and r['stop'] is True
    refs=[REF]
    if arm in TAGS: refs.append(R/'final-projections/live01'/TAGS[arm])
    if arm=='matched': refs.append(L/'live01/q')
    if arm in ('w1','matched','hybrid'): refs.append(R/'compact-hybrid/panel01'/('probe-'+arm))
    for path in refs:
        ref=b.read(path/(k+'.json'))
        assert row['ids']==ref['ids'] and all(r[f]==ref['response'][f] for f in live.FIELDS)
        if path!=REF or arm=='target':
            c=b.native_counts(ref['response'],arm!='target')
            assert pair==(c['proposed'],c['accepted']),(arm,k,pair,c)
    return pair
def launch(folder,arm,probe,step):
    guard()
    folder.mkdir()
    port=b.port_number()
    args=argv(arm,port,probe)
    save(folder/'argv.json',args)
    with b.launch_server(args,b.LIB,folder/'server.log',port,startup_timeout=32):
        for i,k in enumerate(b.KEYS,1):
            ids=b.read(REF/(k+'.json'))['ids']
            payload=b.completion_payload(ids,32 if k=='warm' else 160,8101)
            t=time.perf_counter()
            response=b.request(port,'completion',payload,timeout=32)
            row=dict(wall=time.perf_counter()-t,ids=ids,response=response)
            save(folder/(k+'.json'),row)
            pair=verify(row,k,arm)
            print(f'step={step+i}',folder.name,k,pair,round(row['wall'],5),flush=True)
            if k in ('warm','long'): (folder/(k+'-gpu.txt')).write_text(b.memory())
    print('scope peak bytes',(scope/'memory.peak').read_text().strip(),flush=True)
def dispatch(folder,arm,probe):
    args=b.read(folder/'argv.json')
    assert args==argv(arm,int(args[args.index('--port')+1]),probe)
    log=(folder/'server.log').read_text()
    maps=(folder/'library-maps.txt').read_text()
    libs={Path(x.split()[-1]) for x in maps.splitlines() if re.search(r'/lib(ggml|llama).*\.so',x)}
    assert {p for p in libs if p.parent!=b.LIB}=={D/('probe' if probe else 'lib')/'libllama.so.1'}
    assert {p.name.split('.so')[0] for p in libs}=={'libllama','libllama-common','libllama-server-impl','libggml-cuda','libggml-cpu','libggml','libggml-base'}
    assert (str(L/'witness.so') in maps)==probe and 'dual.gguf' not in maps
    for flag in (['-m','-md'] if arm!='target' else ['-m']):
        name=args[args.index(flag)+1]
        assert name in maps and name in log
    assert {r.split()[-1] for r in maps.splitlines() if '.gguf' in r}=={args[args.index(flag)+1] for flag in (['-m','-md'] if arm!='target' else ['-m'])}
    assert ('loading draft model' in log)==(arm!='target')
    for s in ('n_slots = 1, n_ctx_slot = 4096','n_threads = 4','bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off dc_w1ax=0','dc_tile width=4 tile=4'):
        assert s in log,s
    if arm!='target':
        for s in ('n_max=3, n_min=0, p_min=0.00','draft-dflash2','DFlash target features via device buffer'): assert s in log
    assert ('draft-dflash2' in log)==(arm!='target')
    dc,=re.findall(r'^bitdraft_dc_summary .*$',log,re.M)
    for op in ('mmvq','fattn_vec','fattn_split'): assert re.search(rf'{op}=\d+\(w>1:[1-9]',dc)
    assert b.read(folder/'release.json')=={'returncode':0,'reaped':True}
    got=Counter(re.findall(r'RESCUE (\S+) (\S+)',log))
    expected=set()
    if probe and arm!='target':
        for i in range(5):
            for p in ('gate','up','down'):
                q=arm=='matched' or (i==4 and (arm=='hybrid' or (arm=='down' and p=='down') or (arm=='ud' and p!='gate')))
                expected.add(('Q4_K' if q else 'W1A8',f'blk.{i}.ffn_{p}.'+('weight' if q else 'w1a1_packed')))
    assert set(got)==expected and len(set(got.values()))<=1,(got,expected-set(got))
    assert ('BITDRAFT_PACK_W1 summary' in log)==(probe and arm in TAGS)
    if probe and arm in TAGS:
        stats=b.check_trace(log,0,0)
        assert stats['max_n']==4 and stats['pack_tiled']>0 and stats['down_narrow']>0
        assert all(v==0 for k,v in stats.items() if '_wide' in k)
    if probe: print('dispatch',arm,Counter(k for k,n in got),'calls each',set(got.values()),flush=True)
    return log,dc
def audit(folder,arm,probe):
    log,dc=dispatch(folder,arm,probe)
    times=re.findall(r'(prompt )?eval time =\s*([\d.]+) ms /\s*(\d+) tokens',log)
    assert len(times)==12
    rows={}
    pid=b.read(folder/'server-owner.json')['pid']
    mem=[]
    pairs=[]
    for i,k in enumerate(b.KEYS):
        row=b.read(folder/(k+'.json'))
        pair=verify(row,k,arm)
        pairs.append(pair)
        t=row['response']['timings']
        for j,field in enumerate(('prompt','predicted')):
            prefix,ms,n=times[2*i+j]
            assert bool(prefix)==(j==0) and t[field+'_n']==int(n)
            assert 0<t[field+'_ms'] and abs(t[field+'_ms']-float(ms))<.006
            assert math.isclose(t[field+'_per_second'],(int(n)-j)*1000/t[field+'_ms'])
        assert row['wall']*1000>=t['prompt_ms']+t['predicted_ms']
        rows[k]=dict(proposed=pair[0],accepted=pair[1],wall=row['wall'],prefill=t['prompt_ms']/1000,decode=t['predicted_ms']/1000,prompt=t['prompt_n'],output=t['predicted_n'])
        if k in ('warm','long'):
            sample=(folder/(k+'-gpu.txt')).read_text()
            p,m=re.fullmatch(r'(\d+),\s*(\d+)',sample.strip()).groups()
            assert int(p)==pid and int(m)>0
            mem.append(int(m))
    logged=[(int(p),int(a)) for a,p in re.findall(r'(\d+) accepted /\s*(\d+) generated',log)]
    assert logged==([] if arm=='target' else pairs)
    total={k:sum(r[k] for key,r in rows.items() if key!='warm') for k in rows['warm']}
    assert total['output']==800 and total['prompt']==2572
    print(folder.name,total,mem,flush=True)
    return dict(arm=arm,rows=rows,total=total,memory_mib=mem,dc=dc)
def run(out,mode):
    if mode=='run':
        global scope
        scope=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
        assert int((scope/'memory.max').read_text())<=12<<30 and int((scope/'memory.swap.max').read_text())==0 and len(os.sched_getaffinity(0))<=4
        assert not any(k.startswith(('FM_','RESCUE_')) for k in os.environ)
        guard(int(os.environ['HC_CAP'])+10)
        subprocess.run(['sha256sum','--quiet','-c','pilot.sha256'],check=True,cwd=D)
        out.mkdir()
    results={}
    for i,arm in enumerate([*ARMS,*ARMS,*reversed(ARMS)]):
        probe=i<len(ARMS)
        folder=out/(f'probe-{arm}' if probe else f'{i-len(ARMS)+1:02}-{arm}')
        if mode=='run': launch(folder,arm,probe,i*6)
        rec=audit(folder,arm,probe)
        if not probe: assert rec['dc']==results['probe-'+arm]['dc']
        results[folder.name]=rec
        if i==len(ARMS)-1: print('PROBE_PASS',flush=True)
        if i==2*len(ARMS)-1: print('FORWARD_PASS',flush=True)
    if mode=='run': save(out/'results.json',results)
    else: assert b.read(out/'results.json')==results
    print('COMPACT_DOWN_PASS 36 witness + 72 timing responses')
if __name__=='__main__':
    mode,name=sys.argv[1:]
    assert mode in ('run','audit') and re.fullmatch('panel[0-9]+',name)
    run(D/name,mode)
