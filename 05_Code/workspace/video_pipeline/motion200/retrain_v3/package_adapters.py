"""Verify both Motion200 CoT adapter fingerprints and create separate portable PEFT zip files."""
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import json, hashlib, math
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
runs={
 'archive':(root/'archive_cot_trial','旧轨迹','9124c7cf4aa7f1e074e78c7ccd6a40635b54bf4697a135056a11d4e4434bccc5'),
 'short':(here,'短思考提示轨迹','f043fce58f2fedce4e461134103717cfe0826aa902a608d7338349945746a6e6')}
def read(p):return json.loads(p.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def make(name,run,title,expected):
    records=run/'results/agent'
    a=records/'adapter'
    weights=a/'adapter_model.safetensors'
    data=weights.read_bytes()
    assert sha(data)==expected
    cfg=read(a/'adapter_config.json')
    assert (cfg['peft_type'],cfg['r'],cfg['lora_alpha'],cfg['lora_dropout'])==('LORA',16,32,0.)
    assert cfg['base_model_name_or_path'].endswith('Qwen3.5-9B')
    cfg['base_model_name_or_path']='Qwen/Qwen3.5-9B'
    header=int.from_bytes(data[:8],'little')
    meta=json.loads(data[8:8+header]);meta.pop('__metadata__',None)
    body=memoryview(data)[8+header:]
    prev=total=0
    tensors={}
    for k,v in sorted(meta.items(),key=lambda s:s[1]['data_offsets'][0]):
        start,end=v['data_offsets']
        assert start==prev and end-start==math.prod(v['shape'])*4 and v['dtype']=='F32'
        assert '.language_model.layers.' in k and 16 in v['shape']
        assert k.endswith(('.lora_A.weight','.lora_B.weight'))
        value=np.frombuffer(body[start:end],dtype='<f4')
        assert np.isfinite(value).all() and np.any(value!=0)
        tensors[k]=sha(body[start:end])
        total+=value.size
        prev=end
    assert total==40108032 and len(tensors)==400 and len(body)==prev
    (records/'adapter.sha256').write_text(expected+'  adapter/adapter_model.safetensors\n')
    metrics=read(records/'metrics.json')
    assert metrics['method']=='bf16_lora' and metrics['supervision']==read(records/'supervision.json')
    assert metrics['steps']==(359 if name=='archive' else 271)
    info=read(run/'data/stats.json')
    manifest=dict(training_data=name,method=metrics['method'],base_model=cfg['base_model_name_or_path'],
            lora_rank=16,lora_alpha=32,tensors=len(meta),parameters=total,adapter_dtype='F32',
            train_sha256=info['agent_train']['sha256'],val_sha256=info['agent_val']['sha256'],
            weights_sha256=expected,steps=metrics['steps'])
    filename='Qwen3.5-9B-Motion200-CoT-'+name+'-LoRA.zip'
    output=root/filename
    about=f"""# Motion200 · {title} LoRA

本包只含一个 PEFT 适配器及验证记录，需另备 Qwen/Qwen3.5-9B。解压后用 PEFT 将该目录加载到原始基座上。两套适配器各自独立，需要分别加载。保留原配的聊天模板，启用思考和 write、edit、finish 工具。

训练使用 BF16 非量化基座，LoRA 矩阵按 FP32 保存，rank 16，alpha 32。{metrics['train_tasks']} 个训练任务，{metrics['training_rows']} 条逐步样本，{metrics['steps']} 次更新，1 轮。监督包含当步思考、结束标记和工具调用，输入及历史不计入损失。

留出 {metrics['val_tasks']} 个任务，整体 NLL 从 {metrics['base_nll']:.6f} 降到 {metrics['lora_nll']:.6f}。NLL 按目标 Token 加权，用于衡量给定上下文时对教师答案的预测。成片质量请另看同题评测。

使用 shasum -a 256 -c SHA256SUMS 核对解压后的文件。adapter_config.json 将服务器基座路径改为公开模型标识，权重字节保持不变。
"""
    entries={weights.name:data,'adapter_config.json':(json.dumps(cfg,indent=2)+'\n').encode(),
        'metrics.json':(records/'metrics.json').read_bytes(),'supervision.json':(records/'supervision.json').read_bytes(),
        'manifest.json':(json.dumps(manifest,indent=2)+'\n').encode(),'README.md':about.encode()}
    entries['SHA256SUMS']=''.join(sha(b)+'  '+n+'\n' for n,b in entries.items()).encode()
    tmp=output.with_suffix('.tmp')
    with ZipFile(tmp,'w',compression=ZIP_STORED) as z:
        for n,b in entries.items():z.writestr(n,b)
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(entries) and sha(z.read(weights.name))==expected
    tmp.replace(output)
    decoded={**manifest,'file':filename,'size':output.stat().st_size,'zip_sha256':sha(output.read_bytes())}
    print(filename,total,expected[:12])
    return decoded,tensors
def main():
    choices={};hashes={}
    for name,run in runs.items():choices[name],hashes[name]=make(name,*run)
    old,new=hashes.values()
    assert old.keys()==new.keys()
    choices['distinct_tensors']=sum(old[k]!=new[k] for k in old)
    assert choices['distinct_tensors']==400
    (here/'adapter_manifest.json').write_text(json.dumps(choices,indent=2)+'\n')
    print('Distinct tensors:',choices['distinct_tensors'])
if __name__=='__main__':main()
