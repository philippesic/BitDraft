import json,subprocess,datetime as dt,sys
from pathlib import Path
if len(sys.argv)>1:
    tasks=json.loads(subprocess.check_output(['pueue','status','--json']))['tasks']
    selected=[{k:tasks[i][k] for k in ('id','label','group','status')} for i in sys.argv[1:]]
    with Path('tasks.json').open('x') as f: json.dump(selected,f,indent=2)
total=0
for row in json.loads(Path('tasks.json').read_text()):
    status=row['status']['Done']
    sec=(dt.datetime.fromisoformat(status['end'])-dt.datetime.fromisoformat(status['start'])).total_seconds()
    assert row['group']=='gpu' and row['label'].startswith('jw:bitdraft:compacthybrid')
    print(row['id'],row['label'],status['result'],round(sec,3))
    total+=sec
assert total<600
print('seconds',round(total,3))
