"""Check data package and summarize local or remote training progress."""
import re,json,sys,time,datetime
from pathlib import Path
for m in ('agent','pipeline'):
    path=Path(m+'.log')
    if not path.exists():continue
    lines=path.read_text(errors='replace').splitlines()
    readings={}
    for line in lines:
        if line.startswith('{') and '"step":' in line:
            d=json.loads(line);readings[d['step']]=d
    if not readings:
        print(m,lines[-1][-250:] if lines else 'loading')
        continue
    steps=list(readings.values())
    d=steps[-1];n=d['step']
    total=(json.loads(Path('data/stats.json').read_text())[m+'_train']['rows']+2)//3
    timeof=lambda row:datetime.datetime.fromisoformat(row['time'])
    print(m,n,total,d['time'],d['memory_gb'],'max len',max(max(a['lengths']) for a in steps))
    if n>=5:
        start=steps[-min(50,len(steps))]
        mean=(timeof(d)-timeof(start)).total_seconds()/(d['step']-start['step'])
        print('sec per recent update',round(mean,1),'remaining min',round((total-n)*mean/60))
    if not lines[-1].startswith('{"time"') or n==total:print(lines[-1][-200:])
