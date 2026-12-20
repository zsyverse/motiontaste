from pathlib import Path
import json,time,os
os.chdir(Path(__file__).resolve().parent)
for f in sorted(Path('benchmark/agent').glob('*/*/run_summary.json')):
    s=json.load(open(f))
    if s['stop'].startswith('model_error:') and ('HTTPConnection' in s['stop'] or 'Connection aborted' in s['stop'] or '502' in s['stop']):
        print('resuming',f,s['steps'])
        f.replace(f.with_name('interrupted_'+str(int(time.time()))+'.json'))
