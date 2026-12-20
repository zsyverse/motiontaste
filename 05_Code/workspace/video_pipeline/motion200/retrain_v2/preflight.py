"""Ensure that sources, outputs, and the previous adapter locations are separate."""
import json,hashlib
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,v in json.loads(Path('data/stats.json').read_text()).items():
    assert sha(Path('data',name+'.jsonl'))==v['sha256']
    assert v['full']==v['tasks']
d=json.loads(Path('data/images.json').read_text())
for f,h in d.items():assert sha(Path('pack/images',f))==h,f
for m,h in [('agent','d6ca9160c443cc864e28712728705c1ebcb02f3c19fac1229a54a31b064e7bdb'),('pipeline','6c4a2145983df458d769fef2ba9747aeffb6ae1a12f00ba3ad1d7ccf15f9437f')]:
    p=Path('../results',m,'adapter/adapter_model.safetensors')
    assert sha(p)==h
    assert p.resolve()!=Path('results',m,'adapter/adapter_model.safetensors').resolve()
print('OK all four splits and',len(d),'image files, both old weights verified')
