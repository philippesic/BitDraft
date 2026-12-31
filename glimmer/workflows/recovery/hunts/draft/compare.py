import sys, statistics as st
groups={}
hashes={}
for line in open(sys.argv[1]):
 if line.startswith('case '):
  name=line.split()[1]
  data=groups.setdefault(name,{})
 if line.startswith('n='):
  v=dict(x.split('=') for x in line.split())
  key=v['n'],v['seed']
  if hashes.setdefault(key,v['hash'])!=v['hash']:raise ValueError((name,key,v))
  data.setdefault(int(v['n']),[]).append(float(v['us']))
print('unique outputs',len(set(hashes.values())))
for name,data in groups.items():
 print(name,*(f'n={n} {st.median(a):.2f} [{min(a):.2f},{max(a):.2f}]' for n,a in data.items()))
