import json,subprocess,datetime
total=0
for i,v in json.loads(subprocess.check_output(['pueue','status','-j']))['tasks'].items():
 if not (v['label'] or '').startswith('jw:draft:'):continue
 d=v['status'].get('Done')
 if not d: print(i,'pending');continue
 t=(datetime.datetime.fromisoformat(d['end'])-datetime.datetime.fromisoformat(d['start'])).total_seconds()
 print(i,v['label'],round(t,2),d['result'])
 total+=t
print('seconds',round(total,2))
