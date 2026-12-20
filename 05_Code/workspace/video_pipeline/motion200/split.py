import json,random,collections
from pathlib import Path
root=Path(__file__).resolve().parent
def split(limit=12288):
    files=sorted((root/'pack').glob('*.json'))
    failed={s['id'] for s in json.loads((root/'inspect.json').read_text()) if not s['video_ok']}
    groups=[]
    rejected=[]
    lengths=[]
    for f in files:
        d=json.loads(f.read_text())
        if d['verdict'] != 'accept' or f.stem in failed:
            rejected.append(f.stem)
            continue
        if all(any(s['n']<=limit for s in d[m]) for m in ('agent','pipeline')):
            groups.append(f.stem)
        else: lengths.append(f.stem)
    random.Random(1217).shuffle(groups)
    n=max(1,round(.1*len(groups)))
    return dict(train=groups[n:],val=groups[:n],max_len=limit,verified=len(files),excluded_by_length=lengths,excluded_by_quality=rejected)
if __name__=='__main__':
    import sys
    s=split(int(sys.argv[1]) if len(sys.argv)>1 else 12288)
    print({k:len(v) if isinstance(v,list) else v for k,v in s.items()})
    assert set(s['train']).isdisjoint(s['val']) and s['train'] and s['val']
    (root/'split.json').write_text(json.dumps(s,indent=2))
