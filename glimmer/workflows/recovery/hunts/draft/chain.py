from pathlib import Path
s=Path('bench.cpp').read_text().replace('128 * ggml_tensor_overhead()', '512 * ggml_tensor_overhead()')
a=s.index('    ggml_tensor * t_wu',s.index('static bool run_swiglu'))
b=s.index('    ggml_cgraph * gf',a)
c=s.index('    ggml_backend_tensor_set(t_wu',b)
d=s.index('    ggml_status status',c)
import re
names=re.findall(r'ggml_backend_tensor_set\((t_\w+),',s[c:d])
s=s[:a]+'''    ggml_tensor * down = t_x;
    ggml_tensor * params[5]['''+str(len(names))+'''];
    for(int l=0;l<5;l++){
'''+s[a:b].replace('ctx, t_x,','ctx, down,').replace('ggml_tensor * down      =','down =')+''.join(f'    params[l][{i}]={v};\n' for i,v in enumerate(names))+'''    }
'''+s[b:c]+'''    for(int l=0;l<5;l++){
    if(l) for(auto *w:{&wu,&wg,&wd})for(auto &v:*w)v=rng();
'''+''.join(f'    auto {v}=params[l][{i}];\n' for i,v in enumerate(names))+s[c:d]+'''    }
'''+s[d:]
s=s.replace('j<256','j<48').replace('count()/256','count()/240').replace('n:{16,32}','n:{16,32,15,31}')
Path('chain.cpp').write_text(s)
