import numpy as np
from pathlib import Path
def read(name,file):
 return np.fromfile(Path(name)/file,dtype='i1' if file.startswith('pack') else '<f4')
for file in sorted(p.name for p in Path('off').iterdir() if p.name!='log' and '.' not in p.name):
 if not (Path("on")/file).exists() or " " in file:continue
 a=read('off',file)
 print(file,len(a),*[f'{abs(a.astype(float)-b).max():.6g}/{(a!=b).sum()}' for b in [read(mode,file) for mode in ('on','replaced')]])
def get(file):
 _,n,h,v,_=np.fromfile(file,'<i4',5)
 raw=np.fromfile(file,'<f4',offset=20)
 return raw[:n*h],raw[n*h:n*(h+v)].reshape(n,v)
x,y=get('off.bin')
for mode in ['on','replaced']:
 a,b=get(mode+'.bin')
 print(mode,'embd',abs(x-a).max(),'logits',abs(y-b).max(),'argmax changes',(y.argmax(1)!=b.argmax(1)).sum())
for mode in ['off','on']:
 print('reproduced',mode,Path(mode+'.bin').read_bytes()==Path('../../native/tests/work/cuda_dflash2_5l_b16_fa_'+mode+'_out.bin').read_bytes())
