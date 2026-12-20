import hashlib,json,zipfile
from pathlib import Path
for m,sha in [('agent','d6ca9160c443cc864e28712728705c1ebcb02f3c19fac1229a54a31b064e7bdb'),('pipeline','6c4a2145983df458d769fef2ba9747aeffb6ae1a12f00ba3ad1d7ccf15f9437f')]:
    path=Path('results')/m
    weights=path/'adapter/adapter_model.safetensors'
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==sha
    config=json.loads((weights.parent/'adapter_config.json').read_text())
    config['base_model_name_or_path']='Qwen/Qwen3.5-9B'
    name='Qwen3.5-9B-'+m+'-LoRA.zip'
    with zipfile.ZipFile(name,'w') as z:
        z.write(weights,weights.name)
        z.writestr('adapter_config.json',json.dumps(config,indent=2))
        z.write(path/'metrics.json','metrics.json')
        z.writestr('SHA256SUMS',sha+'  '+weights.name+'\n')
        z.writestr('README.md',f'# Qwen3.5-9B · {m}\n\n本文件仅含 PEFT 适配器，需与 Qwen/Qwen3.5-9B 基座配合使用。训练时为 NF4 量化基座，推理评测使用 BF16 基座、关闭思考。训练集 177 个视频任务，留出验证 20 个任务。metrics.json 为对应模式的目标 token 验证值。\n')
    with zipfile.ZipFile(name) as z:assert z.testzip() is None
    print(name,sha)
