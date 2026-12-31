import json
import subprocess

p = subprocess.Popen(["codex","app-server"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
try:
    for i,(method,params) in enumerate([("initialize",{"clientInfo":{"name":"bitdraft","version":"1"}}),("account/rateLimits/read",{})]):
        print(json.dumps(dict(id=i,method=method,params=params)),file=p.stdin,flush=True)
        for line in p.stdout:
            d=json.loads(line)
            if d.get("id")==i:
                if i:
                    r=d.get("result",{}).get("rateLimits",{})
                    print({k:100-v["usedPercent"] for k,v in r.items() if isinstance(v,dict) and "usedPercent" in v})
                break
finally:
    p.terminate()
