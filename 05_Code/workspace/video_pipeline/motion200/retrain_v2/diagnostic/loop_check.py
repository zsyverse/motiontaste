"""Offline replay of the actual file updates. Only reads existing traces; no code execution, training, or inference.
Check for exact file cycles, or the same saved operation 3 times with the same lead compile error.
No hard veto is implied. Compare to the 177 training trajectories, which all produced a file.
"""
from pathlib import Path
import collections, hashlib, json,os,re,sys
base=Path(__file__).resolve().parents[1]
os.chdir(base)
def h(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def replay(root):
    fs={};history=[];events=[];saved_failures=0
    for step,turn in enumerate(json.load((root/'trace/turns.json').open()),1):
        for op in turn['ops']:
            msg=op.get('result','').split('\n[harness]')[0]
            if not msg.startswith('Saved ') or op['tool'] not in ('write','edit'):
                history=[]
                continue
            paths=[]
            for it in op['args']['items']:
                f=it['path'];paths.append(f)
                if op['tool']=='write':fs[f]=it['content']
                else:
                    assert fs.get(f,'').count(it['old'])==1,(root,step,f)
                    fs[f]=fs[f].replace(it['old'],it['new'],1)
            feedback=msg.partition('\n')[2]
            if feedback.startswith(('FAILED','verdict: REJECT')):saved_failures+=1
            tserror=re.search(r'(?m)^- (src/.+?\.tsx?\(\d+,\d+\): error TS\d+: [^\n]+)',feedback)
            lead=(tserror[1] if tserror else '')[:200]
            action=h([op['tool'],op['args']])
            record=dict(step=step,target=paths,files=h(fs),action=action,lead=lead,feedback=feedback[:34])
            history.append(record)
            if len(history)>=4:
                a,b,c,d=history[-4:]
                if a['files']==c['files'] and b['files']==d['files'] and a['files']!=b['files']:
                    events.append(dict(rule='ABAB',start=a['step'],end=step,trace=history[-4:]))
            if len(history)>=3:
                a,b,c=history[-3:]
                if lead and a['lead']==b['lead']==lead and a['action']==b['action']==action:
                    events.append(dict(rule='repeated_call_and_error',start=a['step'],end=step,trace=history[-3:]))
    for f,body in fs.items():
        assert (root/f).is_file() and (root/f).read_text()==body,(root,f)
    return dict(id=root.name,saved_but_failed=saved_failures,events=events)
def summary(results):
    return dict(n=len(results),loop_tasks=sum(bool(r['events']) for r in results),
         with_ABAB=sum(any(e['rule']=='ABAB' for e in r['events']) for r in results),
         repeat_unchanged_error=sum(any(e['rule']=='repeated_call_and_error' for e in r['events']) for r in results),
         saved_with_failure=sum(r['saved_but_failed'] for r in results))
def main():
    films=json.loads(Path('film_results.json').read_text())
    data={}
    if '--final' in sys.argv:assert films['complete'] and films['diagnostic']['complete']
    for name in ['base','v1','v2','rep110','short','teacher']:
        if name=='teacher':ds=[Path('../videos')/d for d in json.load(open('data/split.json'))['train']]
        else:ds=[Path(r['workspace']) for r in films['runs']+films['diagnostic']['runs'] if r['variant']==name]
        rows=[replay(d) for d in ds]
        summary_row=summary(rows)
        print(name,summary_row,[(r['id'],r['events'][0]['end']) for r in rows if r['events']][:10])
        data[name]=dict(summary=summary_row,flagged=[r for r in rows if r['events']])
    Path('diagnostic/loop_check.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
