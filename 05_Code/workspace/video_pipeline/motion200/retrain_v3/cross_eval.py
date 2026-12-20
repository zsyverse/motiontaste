"""Score the *other* adapter on each fixed validation set with the training objective.
Use --check-data on the Mac to verify score joins, image hashes and teacher labels.
On Lovelace, source env.sh then run python -u cross_eval.py in one allocated GPU step.
"""
from collections import defaultdict
from pathlib import Path
import os, json, hashlib, math, argparse, time, random, contextlib

HERE=Path(__file__).resolve().parent
REMOTE_ARCHIVE=HERE.parent/'motion200_cot_v3_1218'
LOCAL_ARCHIVE=HERE.parent/'archive_cot_trial'
ROOTS={'archive':REMOTE_ARCHIVE if REMOTE_ARCHIVE.is_dir() else LOCAL_ARCHIVE,'short':HERE}
KEYS=('nll','cot_nll','post_cot_nll')
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(path)
def key(r):return r['task'],r['index']
def index(items):
    lookup={key(r):r for r in items}
    assert len(lookup)==len(items)
    return lookup
def weight(r,metric):
    return {'nll':r['targets'],'cot_nll':r['cot_labels'],'post_cot_nll':r['targets']-r['cot_labels']}[metric]
def scores(rows):
    rows=list(rows)
    return {metric:sum(weight(r,metric)*r[metric] for r in rows)/sum(weight(r,metric) for r in rows) for metric in KEYS}
def get_data(name,local_test=False):
    p=ROOTS[name]
    images=p/'pack/images'
    if name=='archive' and local_test and not images.exists():
        images=HERE.parents[1]/'archive_motion200_20261218/retrain_v3/pack/images'
    stats=read(p/'data/stats.json')['agent_val']
    split=read(p/'data/split.json')
    valfile=p/'data/agent_val.jsonl'
    assert stats['sha256']==digest(valfile)
    rows=index([json.loads(l) for l in valfile.read_text().splitlines()])
    base=index(read(p/'results/agent/base_val.json'))
    own=index(read(p/'results/agent/v3_val.json'))
    meta=read(p/'results/agent/metrics.json')
    assert meta['method']=='bf16_lora' and meta['steps']=={'archive':359,'short':271}[name]
    assert len(rows)==stats['rows'] and set(rows)==set(base)==set(own)
    assert {r['task'] for r in rows.values()}==set(split['val'])
    for other in ROOTS.values():
        assert not set(split['val']).intersection(read(other/'data/split.json')['train'])
    hashes=read(p/'data/images.json')
    refs={img for r in rows.values() for img in r['images']}
    for img in refs:
        assert Path(img).name==img and digest(images/img)==hashes[img],img
    for k,r in rows.items():
        a,b=base[k],own[k]
        assert all(a[x]==b[x] for x in ('targets','cot_labels','length','files','kind'))
        assert r['target_tokens']==a['targets'] and r['files']==a['files'] and r['thinking']
        assert 0<a['cot_labels']<a['targets']<a['length']<=split['max_len']
    for tag,ref in [('base',base),('v3',own)]:
        for metric,s in scores(ref.values()).items():assert math.isclose(meta['validation'][tag][metric],s,rel_tol=1e-6)
    print(name,len(rows),'validation steps,',len(refs),'images verified',flush=True)
    return rows,base,own,stats['sha256']
def paired(archive,short):
    groups=defaultdict(list)
    assert set(archive)==set(short)
    for k in archive:groups[k[0]].append(k)
    tasks={name:{model:scores(m[k] for k in ids) for model,m in [('archive',archive),('short',short)]}
           for name,ids in sorted(groups.items())}
    summary={}
    for metric in KEYS:
        values=[v['short'][metric]-v['archive'][metric] for v in tasks.values()]
        rng=random.Random(1217)
        boot=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(5000))
        summary[metric]=dict(short_wins=sum(x<0 for x in values),archive_wins=sum(x>0 for x in values),
          mean_short_minus_archive=sum(values)/len(values),paired_interval95=[boot[125],boot[4875]])
    return dict(tasks=tasks,comparison=summary)
def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-data',action='store_true')
    args=parser.parse_args()
    data={name:get_data(name,args.check_data) for name in ROOTS}
    if args.check_data:
        for name,(_,base,own,_) in data.items():
            assert paired(base,own)['comparison']['nll']['short_wins']==len({k[0] for k in own})
        print('Fixed-set joins and paired-score calculation verified')
        return
    assert ROOTS['archive']==REMOTE_ARCHIVE
    import fcntl
    lock=(HERE/'cross.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(LOCAL_RANK='0',KEEP_ON_GPU='1',HF_HUB_OFFLINE='1')
    import torch
    from safetensors.torch import load_file
    from encode_v3 import encode
    from model import load
    from lowmem import objective
    torch.manual_seed(1217)
    torch.cuda.set_device(0)
    m,proc=load(0)
    params={k.replace('.default.weight','.weight'):p for k,p in m.named_parameters() if p.requires_grad}
    assert len(params)==400 and sum(p.numel() for p in params.values())==40108032
    m.eval()
    files={name:root/'results/agent/adapter/adapter_model.safetensors' for name,root in ROOTS.items()}
    ids={name:digest(f) for name,f in files.items()}
    assert len(set(ids.values()))==2
    @torch.no_grad()
    def apply(name):
        cfg=read(files[name].with_name('adapter_config.json'))
        assert cfg['peft_type']=='LORA' and cfg['r']==16 and cfg['lora_alpha']==32 and cfg['lora_dropout']==0
        state=load_file(str(files[name]),device='cpu')
        assert state.keys()==params.keys()
        for k,p in params.items():
            value=state[k]
            assert value.shape==p.shape and torch.isfinite(value).all()
            p.copy_(value)
        print('adapter',name,ids[name][:12],flush=True)
    @torch.no_grad()
    def evaluate(name,k):
        rows,base,own,_=data[name];row=rows[k];template=base[k]
        os.chdir(ROOTS[name])
        x,start=encode(row,proc)
        n=x['input_ids'].size(1)
        count=template['cot_labels']
        assert n==template['length'] and n-start==template['targets']
        assert x['input_ids'][0,start+count].item()==proc.tokenizer.convert_tokens_to_ids('</think>')
        assert x['input_ids'][0,-2].item()==proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
        value={label:v.item() for label,v in zip(KEYS,objective(m,x,start,split=count))}
        assert all(math.isfinite(v) for v in value.values())
        return dict(template,**value)
    # Each load reproduces held-out anchors for its own labels, before any cross scores are recorded.
    output={}
    for model,name in [('short','archive'),('archive','short')]:
        apply(model)
        mine=data[model][2]
        checks=[]
        for k in [min(mine,key=lambda k:mine[k]['length']),max(mine,key=lambda k:mine[k]['length'])]:
            row=evaluate(model,k)
            delta=max(abs(row[label]-mine[k][label]) for label in KEYS)
            assert delta<.003,(model,k,delta)
            checks.append(dict(task=k[0],index=k[1],max_abs_difference=delta))
        rows,base,own,sha=data[name]
        cache=HERE/('cross_'+name+'_val.json')
        provenance={'set':name,'model':model,'val_sha256':sha,'adapter_sha256':ids}
        record=read(cache) if cache.exists() else {}
        previous=record.get('rows',[]) if record.get('provenance')==provenance else []
        done=index(previous)
        assert set(done)<=set(rows)
        for k in sorted(rows,key=lambda k:-base[k]['length']):
            if k in done:continue
            done[k]=evaluate(name,k)
            if len(done)%5==0 or len(done)==len(rows):
                save(cache,dict(provenance=provenance,checks=checks,rows=[done[i] for i in sorted(done)]))
                print(time.strftime('%F %T'),model,'on',name,len(done),'/',len(rows),flush=True)
        assert set(done)==set(base)
        mapping={'base':base,name:own,model:done}
        output[name]=dict(provenance=provenance,checks=checks,n=len(rows),targets=sum(r['targets'] for r in base.values()),
            scores={label:scores(ref.values()) for label,ref in mapping.items()},**paired(mapping['archive'],mapping['short']))
        save(HERE/'cross_scores.json',output)
        print(json.dumps(output[name]['scores']),flush=True)
    print('Cross evaluation complete',flush=True)
if __name__=='__main__':run()
