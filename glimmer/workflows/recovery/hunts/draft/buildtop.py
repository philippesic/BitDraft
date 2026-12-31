from pathlib import Path
import subprocess as sp,sys,re
d=Path.cwd()
b=(d/'../../native/build').resolve()
commands=sp.check_output(['ninja','-t','commands'],cwd=b,text=True).splitlines()
compile=next(c for c in commands if ' -c ' in c and c.endswith('top-k.cu.o'))
link=next(c for c in commands if ' -o bin/libggml-cuda.so.' in c)
out=d/sys.argv[1]
out.mkdir(exist_ok=True)
obj=str(out/'top.o')
compile=compile.split(' -MD ')[0]+f' -I{b.parent}/src/ggml/src/ggml-cuda -Xptxas=-v -c {d}/top-k.cu -o {obj}'
link=re.sub(r'-Wl,--dependency-file=\S+','',link)
link=re.sub(r'bin/libggml-cuda.so.\S+',str(out/'libggml-cuda.so.1'),link)
link=re.sub(r'\S+/top-k.cu.o',obj,link)
for c in [compile,link]:
 print(c,file=open(out/'cmd','a'))
 sp.run(c,cwd=b,shell=True,check=True)
