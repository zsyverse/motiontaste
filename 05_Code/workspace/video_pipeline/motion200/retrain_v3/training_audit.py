"""Reconcile every logged update with the independently archived training datasets."""
from pathlib import Path
from datetime import datetime
import math, json, statistics, csv
from validation_audit import runs,here,read,rows

def one(path):
    folder=path/'results/agent'
    meta=read(folder/'metrics.json')
    log=rows(folder/'training_steps.jsonl')
    batch=rows(path/'data/agent_train.jsonl')
    events={r['stage']:r for r in log if 'stage' in r}
    history=[r for r in log if 'step' in r]
    assert events['training']['from_step']==0 and events['data_ready']['ranks']==3
    assert [r['step'] for r in history]==list(range(1,meta['steps']+1))
    assert all(1<=len(r['lengths'])<=3 and math.isfinite(r['loss']) and math.isfinite(r['grad']) for r in history)
    assert sum(len(r['lengths']) for r in history)==len(batch)==meta['training_rows']
    assert sum(r['targets'] for r in history)==sum(r['target_tokens'] for r in batch)==meta['supervision']['train']['labels']
    assert events['finished']['nll']==meta['lora_nll']
    for i,r in enumerate(history):
        lr=8e-5*min(1,(i+1)/max(1,.04*len(history)))*(.55+.45*math.cos(math.pi*i/len(history)))
        assert math.isclose(r['lr'],lr,rel_tol=1e-6)
    def when(row):return datetime.fromisoformat(row['time'])
    def seconds(a,b):return int((when(b)-when(a)).total_seconds())
    stats=dict(start=events['training']['time'],last_update=history[-1]['time'],finish=events['finished']['time'],
        updates=len(history),samples=len(batch),steps_seconds=seconds(events['training'],history[-1]),
        baseline_to_finish_seconds=seconds(events['data_ready'],events['finished']),
        model_tokens=sum(sum(r['lengths']) for r in history),
        target_tokens=sum(r['targets'] for r in history),
        max_length=max(max(r['lengths']) for r in history),
        max_gpu_allocated_gib=max(max(r['memory_gb']) for r in history),
        avg_loss_first_30=statistics.mean(r['loss'] for r in history[:30]),
        avg_loss_last_30=statistics.mean(r['loss'] for r in history[-30:]),
        grad_clipped=sum(r['grad']>1 for r in history),
        loss_20=[round(statistics.mean(r['loss'] for r in history[i:i+20]),6) for i in range(0,len(history)-19)])
    return stats,history

def main():
    results={}
    with (here/'training_steps.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out);w.writerow(['model','update','time_EST','learning_rate','loss','grad_norm','target_tokens','model_tokens','memory_gib_peak'])
        for name,path in runs.items():
            s,history=one(path)
            results[name]=s
            print(name,{k:v for k,v in s.items() if k!='loss_20'})
            for row in history:
                w.writerow([name,row['step'],row['time'],row['lr'],row['loss'],row['grad'],row['targets'],sum(row['lengths']),max(row['memory_gb'])])
    assert results['archive']['finish']<results['short']['start']
    results['update_time_reduction']=1-results['short']['steps_seconds']/results['archive']['steps_seconds']
    (here/'training_audit.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
