"""Archive failed calls, then retry only the same IDs once. Wait for the main queue."""
import os,sys,time,subprocess,json,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root.parent)
tasks=list(map(json.loads,open('../work/pilot200/tasks_200.jsonl')))
def retry(subset):
    archive=root/'attempt1'
    archive.mkdir(exist_ok=True)
    attempt=[]
    for t in subset:
        k=t['task_id']
        d=root/'videos'/k
        if d.is_symlink() or not (d/'run_summary.json').is_file() or (archive/k).exists():continue
        s=json.loads((d/'run_summary.json').read_text())
        if s['accepted'] or s['stop'].startswith('model_error: HTTP 40'):continue
        d.rename(archive/k)
        attempt.append(t)
    if not attempt:return
    f=root/f"retry_{attempt[0]['task_id']}.jsonl"
    f.write_text(''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in attempt))
    subprocess.run([sys.executable,'-u','-m','harness.three','--tasks',str(f),'--batch-dir',str(root/'videos'),'--parallel','3'],check=True)
if __name__=='__main__':
    retry([t for t in tasks if t['task_id']=='pp-v88-0075'])
