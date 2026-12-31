import glob,json,statistics
for suite in ['batch1','large']:
 for f in sorted(glob.glob(suite+'/*/result.json')):
  b,d=map(int,f.split('/')[1].split('-'))
  x=json.load(open(f))
  a=x['rows']
  z=json.load(open(f'{suite}/{b}-0/result.json'))['rows']
  assert all(r['timings']['cache_n']==0 and r['timings']['predicted_n']==128 for r in a)
  print(suite,b,d,round(len(a)*128/x['wall'],2),round(statistics.mean(r['wall'] for r in a),3),x['mem'],sum(r['digest']==s['digest'] for r,s in zip(a,z)),sum(r['timings'].get('draft_n',0) for r in a),sum(r['timings'].get('draft_n_accepted',0) for r in a),sum(r['timings']['prompt_n'] for r in a))
