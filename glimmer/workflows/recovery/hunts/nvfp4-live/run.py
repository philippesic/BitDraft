import ast
import ctypes as ct
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

here = Path(__file__).resolve().parent
rec = here.parents[1]
sys.path.insert(0, str(rec.parents[1]))
from bitdraft.runtime.server import completion_payload, launch_server, native_counts, port_number, request, verify_generation

pilot = rec.parent / 'glimmer-pilot/dc_b1_sk8/0'
keys = ['warm', 'code', 'prose', 'math', 'code2']
target = rec / 'local-nvfp4/models/Muse-Glimmer-1.5-30B-NVFP4.gguf'
draft = rec / 'raw-head/v1/w1a8-Q4_K.gguf'
deadline = time.mktime((2026,12,31,4,15,0,0,0,-1))

def load(path):
    return json.loads(path.read_text())

def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2)

def budget():
    value = ast.literal_eval(subprocess.check_output(['python3', rec/'astra_remaining.py'], text=True))
    print(value, time.ctime(), flush=True)
    assert value['primary'] >= 10 and time.time() + 60 < deadline

def command(lib, port, depth, exact, trace):
    env = ['/usr/bin/env', 'GGML_CUDA_DECODE_CONSISTENT=32', 'GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV=8',
           'GGML_CUDA_DC_TILE=4', 'BITDRAFT_PACK_W1WIDE=0', 'BITDRAFT_PACK_TRACE=1']
    if exact:
        env += ['GGML_CUDA_NVFP4_EXACT=1']
    if trace:
        env += [f'LD_PRELOAD={here}/witness.so']
    args = env + [str(lib/'llama-server'), '-m', str(target), '-ngl', '99', '--fit','off',
        '-np','1','-c','512','-b','64','-ub','64','-fa','on','-t','6','--cache-type-k','f16',
        '--cache-type-v','f16','--host','127.0.0.1','--port',str(port),'--metrics','--cache-ram','0',
        '--no-webui','--no-warmup','--jinja','-lv','4','--spec-type','draft-dflash' if depth else 'none']
    if depth:
        args += ['-md',str(draft),'-ngld','99','--spec-draft-n-max',str(depth),
                 '-otd','selector_(predecessor|successor)\\.weight=CPU']
    return args

def memory():
    n = ct.CDLL('libnvidia-ml.so.1')
    assert n.nvmlInit_v2() == 0
    device = ct.c_void_p()
    assert n.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(device)) == 0
    def free():
        info = (ct.c_ulonglong * 3)()
        assert n.nvmlDeviceGetMemoryInfo(device,ct.byref(info)) == 0
        return round(info[1] / 2**20, 2)
    return free

def observe(folder, free, stop):
    with (folder/'memory.tsv').open('x', buffering=1) as fp:
        while not stop.is_set():
            mib = free()
            print(time.monotonic(), mib, file=fp)
            if mib < 112 or time.time() >= deadline:
                print("guard stop", mib, flush=True)
                os.kill(os.getpid(), signal.SIGINT)
                return
            stop.wait(0.05)

def stats(folder, key, port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics',timeout=5) as r:
        (folder/(key+'.metrics')).write_bytes(r.read())
    smi = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    (folder/(key+'.gpu')).write_text(smi)

def check(row, key, depth, reference):
    ids = load(pilot/(key+'.json'))['ids']
    cap = 32 if key == 'warm' else 160
    r = row['response']
    verify_generation(r, completion_payload(ids, cap, 8101), bool(depth))
    assert row['ids'] == ids and row['wall'] > 0
    assert not r['truncated'] and r['timings']['cache_n'] == 0
    assert len(ids) == r['tokens_evaluated'] == r['timings']['prompt_n']
    assert len(r['tokens']) == r['tokens_predicted'] == r['timings']['predicted_n'] <= cap
    counts = native_counts(r, bool(depth))
    assert bool(counts['proposed']) == bool(depth)
    if reference is not None:
        ref = load(reference/(key+'.json'))['response']
        for k in ['tokens','content','stop_type','stopping_word','stop']:
            assert r[k] == ref[k], (key,k,next((i for i,(a,b) in enumerate(zip(r['tokens'],ref['tokens'])) if a!=b),-1))
    return counts

def main():
    out = here/sys.argv[1]
    out.mkdir()
    free = memory()
    step = 0
    lib = rec/'integrated/build/bin' if sys.argv[2] == 'stock' else here/'build/bin'
    ref = None
    for arm in sys.argv[3:]:
        depth = int(arm[0])
        exact = 'e' in arm
        trace = 't' in arm
        folder = out/arm
        folder.mkdir()
        budget()
        idle = free()
        print(arm,'idle',idle,flush=True)
        assert idle >= 15565
        if depth:
            assert ref is not None
            target_peak = headroom(ref)
            assert target_peak >= 960, target_peak
        port = port_number()
        args = command(lib,port,depth,exact,trace)
        save(folder/'argv.json',args)
        stop = threading.Event()
        watcher = threading.Thread(target=observe,args=(folder,free,stop))
        watcher.start()
        try:
            with launch_server(args,lib,folder/'server.log',port,startup_timeout=45):
                maps = (folder/'library-maps.txt').read_text()
                libs = {Path(l.split()[-1]) for l in maps.splitlines() if re.search('/lib(ggml|llama).*so',l)}
                assert libs and all(p.parent==lib for p in libs), libs
                stats(folder,'init',port)
                for key in keys:
                    ids = load(pilot/(key+'.json'))['ids']
                    payload = completion_payload(ids, 32 if key=='warm' else 160, 8101)
                    start = time.perf_counter()
                    response = request(port,'completion',payload,timeout=35)
                    row = dict(wall=time.perf_counter()-start,ids=ids,response=response)
                    save(folder/(key+'.json'),row)
                    stats(folder,key,port)
                    c = check(row,key,depth,ref)
                    step += 1
                    print(f'step={step}',arm,key,c,round(row['wall'],4),free(),flush=True)
        finally:
            stop.set()
            watcher.join()
        assert load(folder/'release.json') == dict(reaped=True,returncode=0)
        print(arm,'min_free',headroom(folder),flush=True)
        if ref is None:
            assert not depth
            ref = folder
    print('LIVE_FINISHED',flush=True)

def headroom(folder):
    return min(float(line.split()[1]) for line in (folder/'memory.tsv').read_text().splitlines())

if __name__ == '__main__':
    main()
