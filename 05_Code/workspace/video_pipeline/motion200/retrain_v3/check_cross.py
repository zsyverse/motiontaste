"""Recompute the three-way table and per-task deltas from scores and local labels."""
from pathlib import Path
from cross_eval import get_data, read, index, weight, scores, paired, KEYS, HERE
import json, math, csv

def run():
    verified={}
    adapters=read(HERE/'adapter_manifest.json')
    cross=read(HERE/'cross_scores.json')
    assert set(cross)=={'archive','short'}
    for name,other in [('archive','short'),('short','archive')]:
        rows,base,own,sha=get_data(name,True)
        item=read(HERE/('cross_'+name+'_val.json'))
        prov=item['provenance']
        assert prov==cross[name]['provenance']
        assert prov['model']==other and prov['set']==name and prov['val_sha256']==sha
        assert all(prov['adapter_sha256'][a]==adapters[a]['weights_sha256'] for a in ['archive','short'])
        assert len(item['checks'])==2 and max(c['max_abs_difference'] for c in item['checks'])<.003
        alt=index(item['rows'])
        assert set(rows)==set(alt)
        for k,b in base.items():
            a=alt[k]
            assert all(a[c]==b[c] for c in b if c not in KEYS)
            assert all(math.isfinite(a[c]) and a[c]>0 for c in KEYS)
            combined=sum(a[c]*weight(a,c) for c in KEYS[1:])/a['targets']
            assert abs(combined-a['nll'])<1e-5
        mapping={'base':base,name:own,other:alt}
        for m,group in mapping.items():
            computed=scores(group.values())
            assert all(math.isclose(computed[c],cross[name]['scores'][m][c],rel_tol=1e-9) for c in KEYS)
        audited=paired(mapping['archive'],mapping['short'])
        assert audited['comparison']==cross[name]['comparison'] and audited['tasks']==cross[name]['tasks']
        by_task={}
        for task in audited['tasks']:
            by_task[task]={m:scores(a for k,a in group.items() if k[0]==task) for m,group in mapping.items()}
        verified[name]=by_task
        print(name,'scores verified',len(rows),len(by_task))
        print(json.dumps(cross[name]['scores']))
        print(json.dumps(cross[name]['comparison']))
    with (HERE/'cross_per_video.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['reference','task','metric','base','archive','short','short_minus_archive'])
        for name,by_task in verified.items():
            for task,v in by_task.items():
                for metric in KEYS:
                    writer.writerow([name,task,metric,v['base'][metric],v['archive'][metric],v['short'][metric],v['short'][metric]-v['archive'][metric]])
    paired_ids=sorted(set(verified['archive']) & set(verified['short']))
    # Average each model within a task then across tasks. Each teacher style gets equal weight.
    assert len(paired_ids)==19
    balanced={}
    for metric in KEYS:
        by_task={t:{m:sum(verified[n][t][m][metric] for n in verified)/2 for m in ['base','archive','short']} for t in paired_ids}
        scores_={m:sum(a[m] for a in by_task.values())/len(by_task) for m in ['base','archive','short']}
        wins_={m:sum(a[m]==min(a.values()) for a in by_task.values()) for m in scores_}
        balanced[metric]=dict(mean=scores_,wins=wins_,tasks=by_task)
    (HERE/'balanced_scores.json').write_text(json.dumps(balanced,indent=2)+'\n')
    print('Equal style & task weights',[(k,balanced[k]['mean'],balanced[k]['wins']) for k in KEYS])
if __name__=='__main__':run()
