"""CPU preflight of the same answer IDs used to train the adapter."""
from pathlib import Path
import json,ast,os
from types import SimpleNamespace
from transformers import AutoProcessor
source=Path('train_v3.py')
code=ast.parse(source.read_text())
code.body=[fn for fn in code.body if isinstance(fn,ast.FunctionDef) and fn.name=='audit_targets']
exec(compile(code,str(source),'exec'))
proc=AutoProcessor.from_pretrained(os.environ['QWEN_BASE'],local_files_only=True)
r=list(map(json.loads,open('pilot/data/agent_train.jsonl')))
print(audit_targets(r,'pilot'))
for field,value in [('thinking',False),('answer','\n</think>\n\n<tool_call></tool_call>')]:
 try:audit_targets([dict(r[0],**{field:value})],'negative')
 except ValueError:continue
 raise RuntimeError('negative control passed')
print('negative controls rejected')
