import ast,os,sys,struct,re,datetime as dt,subprocess,time,math
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo
D=Path(__file__).resolve().parent
P=D.parent/'first-miss'
sys.path.insert(0,str(P))
import run as fm
from run import b,live,REC,PREV
L=D.parent/'layer-rescue'
tags=['w','g','u','gu','d','gd','ud','gud']
assert __debug__

def guard(seconds=40,idle=True):
    value=subprocess.check_output(['timeout','8','python3',D.parent/'astra_remaining.py'],text=True)
    now=dt.datetime.now(ZoneInfo('America/Los_Angeles'))
    print(now.isoformat(),value.strip(),flush=True)
    assert ast.literal_eval(value)['primary']>=10,'HANDOFF'
    assert now+dt.timedelta(seconds=seconds)<now.replace(hour=5,minute=40,second=0,microsecond=0)
    if not idle: return
    for _ in range(4):
        gpu,used,util=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        assert not b.memory().strip() and 'RTX 5080' in gpu and int(used)<1024,(gpu,used,util)
        if int(util)<10:
            print('idle',gpu,used,util,flush=True)
            return
        time.sleep(1)
    raise RuntimeError('GPU busy')

def reference():
    both=[list(REC.iter_unpack((P/'unary01'/t/'stream.bin').read_bytes())) for t in tags[:2]]
    n=0
    for k in b.KEYS:
        row=b.read(PREV/'01-target'/(k+'.json'))
        gold=row['response']['tokens']
        for i in range(len(gold)-2):
            w,q=[x[n] for x in both]
            assert w[:5]==q[:5] and w[:2]==(len(row['ids'])+i,gold[i])
            yield (w[0],w[1],gold[i+1],*w[6:22],*q[6:22])
            n+=1
    assert n==820==len(both[0])==len(both[1])

def natural(folder):
    return folder.parent.name.startswith('live')

def argv(folder,port):
    tag=folder.name
    args=fm.argv(P/'unary01'/('q' if tag=='q' else 'w'),port)
    for i,a in enumerate(args):
        if a.startswith(('FM_FILE=','FM_SCORES=','FM_UNARY=')):
            args[i]=a.split('=')[0]+'='+str(folder/Path(a).name)
        if a.startswith('LD_LIBRARY_PATH='):
            args[i]='LD_LIBRARY_PATH='+str(D/'lib')+':'+str(L/'lib')+':'+str(b.LIB)
    if natural(folder):
        args.remove('FM_DENSE=1')
    else:
        args[1:1]=['RESCUE_IDS='+str(L/'ids.bin'),'RESCUE_RANK='+str(folder/'rank.txt')]
    args[args.index('-md')+1]=str(L/'dual.gguf')
    args.insert(1,'RESCUE_MASK='+str(tags.index(tag)))
    for opt in ['-t','-tb','-td','-tbd','--threads-http']:
        args[args.index(opt)+1]='1' if opt=='--threads-http' else '2'
    args.insert(1,'LD_PRELOAD='+str(L/'witness.so'))
    return args

def verify(folder,k,row,raw):
    tag=folder.name
    ref=b.read(PREV/'01-target'/(k+'.json'))
    r=row['response']
    assert row['ids']==ref['ids']
    assert all(r[field]==ref['response'][field] for field in live.FIELDS)
    assert not r['truncated'] and r['stop_type']=='limit' and r['timings']['cache_n']==0
    assert len(row['ids'])==r['tokens_evaluated']==r['timings']['prompt_n']
    assert len(r['tokens'])==r['tokens_predicted']==(32 if k=='warm' else 160)
    b.verify_generation(r,b.completion_payload(row['ids'],len(r['tokens']),8101),True)
    records,pair=fm.parse(raw,row['ids'],r['tokens'],not natural(folder))
    c=b.native_counts(r,True)
    assert pair==(c['proposed'],c['accepted'])
    if natural(folder) and tag in ['w','q']:
        assert c==b.native_counts(b.read(PREV/fm.base(tag)/(k+'.json'))['response'],True)
    return records,pair

def dispatch(folder):
    log=(folder/'server.log').read_text()
    tag=folder.name
    args=b.read(folder/'argv.json')
    assert args==argv(folder,int(args[args.index('--port')+1]))
    maps=(folder/'library-maps.txt').read_text()
    assert str(L/'witness.so') in maps
    libs={Path(x.split()[-1]) for x in maps.splitlines() if re.search(r'/lib(ggml|llama).*\.so',x)}
    assert {p for p in libs if p.parent!=b.LIB}=={L/'lib/libllama-common.so.1',D/'lib/libllama.so.1'}
    for flag in ('-md','-m'):
        name=args[args.index(flag)+1]
        assert name in maps and name in log
    for phrase in ('fusion=off dc_w1ax=0','n_max=3, n_min=0, p_min=0.00','draft-dflash2','n_threads = 2','DFlash target features via device buffer','bitdraft_dc_summary limit=32 split_kv_cap=8','dc_tile width=4 tile=4'):
        assert phrase in log
    got=Counter(re.findall(r'RESCUE (\S+) (\S+)',log))
    expected=set()
    for j in range(5):
        for p in ('gate','up','down'):
            dense=j==4 and p[0] in tag
            expected.add(('Q4_K' if dense else 'W1A8',f'blk.{j}.ffn_{p}.'+('weight' if dense else 'w1a1_packed')))
    assert set(got)==expected and len(set(got.values()))==1,(got,expected-set(got))
    assert ('BITDRAFT_PACK_W1 summary' in log)==(tag!='q')
    if tag!='q':
        stats=b.check_trace(log,0,2)
        assert stats['max_n']==4 and stats['pack_tiled']>0 and stats['down_narrow']>0
    assert b.read(folder/'release.json')=={'returncode':0,'reaped':True}
    print('dispatch',tag,len([x for x,y in got if x=='Q4_K']),'Q4_K of 15, width 4, calls each',next(iter(got.values())),flush=True)

def rows(folder):
    data=(folder/'stream.bin').read_bytes()
    if folder.name in ('w','q'):
        control=P/('miss02/live'+folder.name if natural(folder) else 'unary01/'+folder.name)
        fm.match(data,(control/'stream.bin').read_bytes())
    for name in ('unary','scores'):
        assert (folder/(name+'.bin')).stat().st_size==len(data)//REC.size*192
    results={}
    for k in b.KEYS:
        row=b.read(folder/(k+'.json'))
        n=row['trace_bytes']
        results[k]=verify(folder,k,row,data[:n])
        data=data[n:]
    assert not data
    return results

def launch(folder,step):
    guard(55)
    folder.mkdir()
    port=b.port_number()
    args=argv(folder,port)
    live.save(folder/'argv.json',args)
    offset=0
    with b.launch_server(args,b.LIB,folder/'server.log',port,startup_timeout=32):
        for i,k in enumerate(b.KEYS,1):
            ids=b.read(PREV/'01-target'/(k+'.json'))['ids']
            start=time.monotonic()
            r=b.request(port,'completion',b.completion_payload(ids,32 if k=='warm' else 160,8101),timeout=36)
            raw=(folder/'stream.bin').read_bytes()[offset:]
            row=dict(response=r,ids=ids,trace_bytes=len(raw))
            live.save(folder/(k+'.json'),row)
            records,pair=verify(folder,k,row,raw)
            offset+=len(raw)
            print(f'step={step+i}',folder.name,k,len(records),pair,round(time.monotonic()-start,3),flush=True)
    dispatch(folder)
    rows(folder)
    if not natural(folder):
        assert len((folder/'rank.txt').read_text().splitlines())==820
    if folder.name in ['w','gud']:
        prior=L/('live01' if natural(folder) else 'dense02')/('4' if folder.name=='gud' else 'w')
        fm.match((folder/'stream.bin').read_bytes(),(prior/'stream.bin').read_bytes())
        if not natural(folder):assert (folder/'rank.txt').read_bytes()==(prior/'rank.txt').read_bytes()
        print('endpoint exact',folder.name,flush=True)
    print('verified',folder.name,'peak',(scope/'memory.peak').read_text().strip(),flush=True)

if __name__=='__main__':
    action=sys.argv[1]
    if action:
        assert re.fullmatch('(dense|live)[0-9]+',action)
        scope=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
        assert int((scope/'memory.max').read_text())<=12<<30 and int((scope/'memory.swap.max').read_text())==0 and len(os.sched_getaffinity(0))<=3
        assert not any(k.startswith(('FM_','RESCUE_')) for k in os.environ)
        guard(int(os.environ['LR_CAP'])+8)
        (D/action).mkdir(exist_ok=True)
        for i,tag in enumerate(sys.argv[2:]):
            assert tag in tags
            launch(D/action/tag,6*i)
        print('RESCUE_PASS',flush=True)
