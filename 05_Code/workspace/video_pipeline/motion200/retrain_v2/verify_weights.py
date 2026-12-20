"""Confirm downloaded adapters, training coverage and paired, answer-only loss metrics."""
from pathlib import Path
import hashlib,os,json,math,struct,zipfile,sys
from collections import Counter
import numpy as np
os.chdir(Path(__file__).resolve().parent)
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def adapter(p):
    with open(p,'rb') as f:
        hdr=struct.unpack('<Q',f.read(8))[0]
        d=json.loads(f.read(hdr))
        data=f.read()
    out={}
    for k,r in d.items():
        if k=='__metadata__':continue
        assert r['dtype']=='F32' and '.lora_' in k
        lo,hi=r['data_offsets']
        a=np.frombuffer(data,dtype='<f4',count=(hi-lo)//4,offset=lo).reshape(r['shape'])
        assert np.isfinite(a).all() and np.count_nonzero(a)
        out[k]=a
    assert len(out)==400 and sum(x.size for x in out.values())==40108032
    return out
def validate_metrics(m):
    root=Path('results')/m
    metrics=load(root/'metrics.json')
    s=load('data/stats.json')
    assert metrics['training_rows']==s[m+'_train']['rows']
    assert metrics['eval_rows']==s[m+'_val']['rows']
    assert metrics['steps']==(metrics['training_rows']+2)//3 and metrics['world_size']==3
    steps={}
    for line in Path(m+'.log').read_text(errors='replace').splitlines():
        if line.startswith('{') and '"step":' in line:
            d=json.loads(line)
            steps[d['step']]=d
    assert set(steps)==set(range(1,metrics['steps']+1))
    assert sum(len(x['lengths']) for x in steps.values())==metrics['training_rows']
    assert all(math.isfinite(x['loss']) and math.isfinite(x['grad']) for x in steps.values())
    report={'steps':len(steps),'max_length':max(max(x['lengths']) for x in steps.values()),'answer_tokens':sum(x['targets'] for x in steps.values()),'peak_gib':max(max(x['memory_gb']) for x in steps.values())}
    val=list(map(json.loads,open('data/'+m+'_val.jsonl')))
    ref=sorted((r['task'],r['index']) for r in val)
    keys=None;records={}
    for k in ['base','v1','v2']:
        aa=load(root/(k+'_val.json'))
        assert [(r['task'],r['index']) for r in aa]==ref
        ids=[(r['task'],r['index'],r['targets'],r['length']) for r in aa]
        if keys is not None:assert keys==ids
        keys=ids
        records[k]=aa
        x=metrics['validation'][k]
        for metric,cond in [('nll',lambda r:True),('legacy_nll',lambda r:r['legacy']),('restored_nll',lambda r:not r['legacy']),('segment_nll',lambda r:any('Segment_' in p for p in r['files']))]:
            sel=[r for r in aa if cond(r)]
            score=sum(r['targets']*r['nll'] for r in sel)/sum(r['targets'] for r in sel)
            assert abs(score-x[metric])<1e-9,(k,metric,score,x[metric])
    # Keep each task intact in paired comparisons, regardless of its row count.
    per_task={}
    for task in sorted({r['task'] for r in val}):
        scores={}
        for k,aa in records.items():
            subset=[r for r in aa if r['task']==task]
            scores[k]=sum(r['nll']*r['targets'] for r in subset)/sum(r['targets'] for r in subset)
        per_task[task]=scores
    report['task_wins_v1']=sum(v['v2']<v['v1'] for v in per_task.values())
    report['task_wins_base']=sum(v['v2']<v['base'] for v in per_task.values())
    report['per_task']=per_task
    return report
def bundle(m):
    root=Path('results')/m
    file=root/'adapter/adapter_model.safetensors'
    sha256=sha(file)
    assert sha256 in Path('server.sha256').read_text()
    w=adapter(file)
    old=adapter(Path('..')/file)
    assert w.keys()==old.keys()
    assert all(w[k].shape==old[k].shape for k in w)
    report=validate_metrics(m)
    report.update(sha256=sha256,tensors=len(w),different_from_v1=sum(not np.array_equal(w[k],old[k]) for k in w))
    assert report['different_from_v1']>0
    (root/'verified.json').write_text(json.dumps(report,indent=2)+'\n')
    cfg=load(root/'adapter/adapter_config.json')
    assert cfg['r']==16 and cfg['lora_alpha']==32
    cfg['base_model_name_or_path']='Qwen/Qwen3.5-9B'
    name=f'Qwen3.5-9B-{m}-LoRA-v2.zip'
    with zipfile.ZipFile(name+'.part','w') as z:
        z.write(file,file.name)
        z.writestr('adapter_config.json',json.dumps(cfg,indent=2)+'\n')
        for p in sorted(root.glob('*.json')):z.write(p,p.name)
        z.write('DATA_V2.md','DATA_V2.md')
        z.writestr('SHA256SUMS',sha256+'  '+file.name+'\n')
        z.writestr('README.md',f'# Qwen3.5-9B · {m} · V2\n\n这是 PEFT LoRA 适配器，需要 Qwen/Qwen3.5-9B 基座。解压后按文件夹路径加载，推理评测使用 BF16 基座与关闭思考的模板。权重不含基座。详见 DATA_V2.md 与 metrics.json。\n')
    with zipfile.ZipFile(name+'.part') as z:
        assert z.testzip() is None and hashlib.sha256(z.read(file.name)).hexdigest()==sha256
    Path(name+'.part').replace(name)
    print(name,sha(name),{k:v for k,v in report.items() if k!='per_task'})
if __name__=='__main__':
    for mode in sys.argv[1:] or ['agent','pipeline']:bundle(mode)
