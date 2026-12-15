"""After rebuild_iter.py on a style iteration: relabel style_cue tokens -> named_style where the checker says a style
name is used inside a tokens cue (the prompt names the style, so the label must say so), then re-check.
usage: python3 -I style_post.py <iteration dir>   (run from /Users/zhoushengyao/data)"""
import json, os, re, subprocess, sys
d = sys.argv[1].rstrip('/')
CHK = ['python3', '-I', 'seed_sources/prompt_pool/check_tasks.py', d + '/tasks.jsonl']
def run():
    out = subprocess.run(CHK, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    rep = open(d + '/check_report.md', encoding='utf-8').read()
    flagged = set(re.findall(r'^- (pp-[\w-]+): [^\n]*style name inside a tokens cue', rep, re.M))
    fails = json.load(open(d + '/check_fails.json'))
    return out, flagged, fails
if not os.path.getsize(d + '/tasks.jsonl'):
    print(os.path.basename(d), 'empty'); sys.exit()
out, flagged, fails0 = run()
T = [json.loads(l) for l in open(d + '/tasks.jsonl', encoding='utf-8')]
changed = []
for t in T:
    if t['task_id'] in flagged and t['meta'].get('style_cue') == 'tokens':
        t['meta']['style_cue'] = 'named_style'
        t['meta']['notes'] = (str(t['meta'].get('notes') or '') + ' [main session: style_cue relabelled tokens -> named_style, the request names the style]').strip()
        changed.append(t['task_id'])
def dump(rows):
    with open(d + '/tasks.jsonl.tmp', 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.replace(d + '/tasks.jsonl.tmp', d + '/tasks.jsonl')
if changed:
    dump(T); out, flagged2, fails1 = run()
    bad = [i for i in changed if i in fails1 and i not in fails0]
    if bad:   # relabel made it fail: put the old label back
        for t in T:
            if t['task_id'] in bad:
                t['meta']['style_cue'] = 'tokens'; t['meta']['notes'] = t['meta']['notes'].replace(' [main session: style_cue relabelled tokens -> named_style, the request names the style]', '')
        dump(T); out, _, fails1 = run()
    print(os.path.basename(d), 'relabelled', len(changed) - len(bad), 'reverted', len(bad), '|', out[:60])
else:
    print(os.path.basename(d), 'no relabel |', out[:60])
