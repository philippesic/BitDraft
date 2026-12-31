import json,os,sys,time
from pathlib import Path
here=Path.cwd()
sys.path.insert(0,str(here.parents[3]))
from bitdraft.runtime.server import completion_payload,launch_server,native_counts,port_number,request
pilot=here.parents[2]/'glimmer-pilot/dc_b1_sk8'
lib=here/'odd/bin'
start=time.monotonic()
for i,arm in enumerate(sys.argv[2:]):
    depth,tile=map(int,arm.split('/'))
    out=Path(sys.argv[1])/f'{i}-{depth}-{tile}'
    opts=json.loads((pilot/str(7 if depth else 0)/'argv.json').read_text())
    port=port_number()
    opts[opts.index('--port')+1]=str(port)
    if depth: opts[-1]=str(depth)
    opts[3:4]=['GGML_CUDA_DC_TILE=4',f'GGML_CUDA_DC_TAIL={tile-4}',str(lib/'llama-server')]
    rows=[]
    with launch_server(opts,lib,out/'server.log',port,startup_timeout=55):
        assert str(lib/'libggml-cuda.so') in (out/'library-maps.txt').read_text()
        for key in ['warm','code','prose','math','code2','long']:
            ref=json.loads((pilot/'0'/f'{key}.json').read_text())
            ids=ref['ids']
            payload=completion_payload(ids,32 if key=='warm' else 160,8101)
            t=time.monotonic()
            r=request(port,'completion',payload)
            wall=time.monotonic()-t
            assert r['tokens_evaluated']==len(ids) and r['generation_settings']['temperature']==0 and not r['truncated']
            exact=r['tokens']==ref['response']['tokens']
            c=native_counts(r,bool(depth))
            (out/f'{key}.json').write_text(json.dumps(dict(wall=wall,response=r,ids=ids)))
            print('step='+str(i*6+len(rows)+1),arm,key,round(wall,3),exact,c)
            assert exact and (not depth or c['proposed'])
            rows.append((len(r['tokens']),wall,r['timings']['predicted_ms']))
    n,w,p=map(sum,zip(*rows[1:]))
    print('RESULT',arm,n/w,(n-5)*1000/p,'elapsed',time.monotonic()-start)
print('VERIFY_DONE')
