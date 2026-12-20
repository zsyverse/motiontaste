from pathlib import Path
import subprocess,time,json,sys,os,collections
root=Path(__file__).resolve().parent
os.chdir(root)
host='motion-gpu'
ssh=['ssh','-o','ClearAllForwardings=yes','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3']
def remote(cmd):
    return subprocess.run(ssh+[host,cmd],timeout=45).returncode==0
def sync():
    subprocess.run(['rsync','-az','--timeout=120','-e',' '.join(ssh),'pack','model.py','train.py','distributed.sh','split.json',host+':motion200_1217/'],check=True,timeout=300)
def cycle():
    summaries=[json.loads(f.read_text()) for f in Path('videos').glob('*/run_summary.json')]
    clean=sum(s['accepted'] and not s['exclusions'] for s in summaries)
    valid=sum(s['accepted'] for s in summaries)
    status={'time':time.ctime(),'ended':len(summaries),'accepted':valid,'clean':clean,'reasons':dict(collections.Counter(s['stop'][:18] for s in summaries))}
    print(status,flush=True)
    Path('progress.json').write_text(json.dumps(status,indent=2))
    if len(list(Path('pack').glob('*.json')))<valid:
        subprocess.run([sys.executable,'pack.py'],check=True)
    if valid>=5:
        subprocess.run([sys.executable,'split.py','13312'],check=True)
        sync()
    old=Path('../batch_heygen8_20261217')
    if len(list((old/'qwen9b').glob('*/run_summary.json')))==8 and not Path('released').exists():
        if remote(r"""if tmux has-session -t '=heygen8-qwen9b-b' 2>/dev/null; then
         ps -p 3765520 -o command= |grep -q 'Qwen3.5-9B.*31164' || exit 1
         curl -sfm 6 --noproxy '*' http://127.0.0.1:31164/metrics | grep -Eq '^vllm:num_requests_running.* 0(\.0+)?$' || exit 1
         tmux send-keys -t heygen8-qwen9b-b:0.0 C-c
         fi"""):Path('released').touch()
    if valid<len(summaries) and not subprocess.run(["tmux","has-session","-t","=motion200-repairs"],capture_output=True).returncode==0:
        # Retry completed failures only. The main worker submits each ID exactly once.
        if any(not json.loads(f.read_text())["accepted"] and not (Path('attempt1')/f.parent.name).exists()
               and not json.loads(f.read_text())["stop"].startswith("model_error: HTTP 40")
               for f in Path('videos').glob('*/run_summary.json')):
            subprocess.run(["tmux","new-session","-d","-s","motion200-repairs","-c",str(root),
               """python3 -u -c 'from retry import retry,tasks; retry(tasks)' >>repairs.log 2>&1"""],check=True)
            return False
    if len(summaries)==200 and valid==200 and valid==len(list(Path('pack').glob('*.json'))):
        if remote("""cd ~/motion200_1217 && (tmux has-session -t '=motion200-training' 2>/dev/null || tmux new-session -d -s motion200-training 'bash distributed.sh >>distributed.log 2>&1')"""):
            Path('launched').touch()
            return True
while True:
    try:
        if cycle():break
    except Exception as exc:print(time.ctime(),repr(exc),flush=True)
    time.sleep(120)
