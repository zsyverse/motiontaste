"""Rebuild tasks_all.jsonl, review.json and tasks.jsonl (reviewed tasks only) of an iteration from its part files.
usage: python3 -I rebuild_iter.py <iteration dir> [--revise]   (--revise: no review needed, tasks.jsonl = all parts)
"""
import json, sys, glob, os, re, collections
d = sys.argv[1].rstrip('/'); revise = '--revise' in sys.argv
def lines(p):
    out = []
    for l in open(p, encoding='utf-8'):
        l = l.strip()
        if not l: continue
        try: out.append(json.loads(l))
        except Exception: print('  bad line in', os.path.basename(p))
    return out
parts = sorted(glob.glob(d + '/tasks_[pq]*.jsonl')) if not revise else sorted(glob.glob(d + '/tasks_[0-9]*.jsonl'))
tasks = {}
for p in parts:
    for t in lines(p):
        tid = t.get('task_id') or t.get('id')
        if tid and tid not in tasks: tasks[tid] = t
allt = [tasks[k] for k in sorted(tasks)]
def dump(p, rows):
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.replace(tmp, p)
review = {}
for p in sorted(glob.glob(d + '/review_[a-z][0-9]*.json')):
    try: r = json.load(open(p, encoding='utf-8'))
    except Exception as e: print('  unreadable', os.path.basename(p), e); continue
    for k, v in r.items():
        if isinstance(v, dict) and v.get('verdict') in ('accept', 'revise', 'reject'): review[k] = v
        else: print('  bad verdict', k, str(v)[:60])
review = {k: v for k, v in review.items() if k in tasks}
if revise:   # from 2026-12-02: a revised task enters only once its re-review exists (accept); unreviewed ones wait in tasks_all.jsonl
    dump(d + '/tasks_all.jsonl', allt)
    dump(d + '/tasks.jsonl', [t for t in allt if (t.get('task_id') or t.get('id')) in review])
    if review:
        json.dump(review, open(d + '/review.json.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=0); os.replace(d + '/review.json.tmp', d + '/review.json')
    print(os.path.basename(d), 'tasks', len(allt), 're-reviewed', len(review), dict(collections.Counter(v['verdict'] for v in review.values()))); sys.exit()
dump(d + '/tasks_all.jsonl', allt)
dump(d + '/tasks.jsonl', [t for t in allt if (t.get('task_id') or t.get('id')) in review])
json.dump(review, open(d + '/review.json.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=0); os.replace(d + '/review.json.tmp', d + '/review.json')
c = collections.Counter(v['verdict'] for v in review.values())
print(os.path.basename(d), 'written', len(allt), 'reviewed', len(review), dict(c))
