"""Resume a failed second attempt from its executed prefix without reusing rejected calls as supervision."""
import json,shutil,sys,subprocess,os
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root.parent)
tasks={t['task_id']:t for t in map(json.loads,open('../work/pilot200/tasks_200.jsonl'))}
for k in sys.argv[1:]:
    d=root/'videos'/k
    s=json.loads((d/'run_summary.json').read_text())
    if s['accepted'] or (root/'attempt2'/k).exists():continue
    backup=root/'attempt2'/k
    backup.parent.mkdir(exist_ok=True)
    shutil.copytree(d,backup)
    if s['steps']>=15 or s['stop']=='repeated_failure':
        d.rename(backup.parent/(k+'.original'))
    else:
        (d/'run_summary.json').unlink()
    f=root/('rescue_'+k+'.jsonl')
    f.write_text(json.dumps(tasks[k],ensure_ascii=False)+'\n')
    subprocess.run([sys.executable,'-u','-m','harness.three','--tasks',str(f),'--batch-dir',str(d.parent)],check=True)
