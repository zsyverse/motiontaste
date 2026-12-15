# v136 tasks revise v135 tasks, which replace pool tasks: make meta.replaces name the whole chain,
# so the merge removes the original pool task when the second revision is accepted.
import json, os
I = "/Users/zhoushengyao/data/seed_sources/prompt_pool/iterations"
def rows(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
first = {t["task_id"]: t["meta"].get("replaces") or [] for t in rows(I + "/v135_revise_old_pool/tasks_all.jsonl")}
p = I + "/v136_revise_old_pool2/tasks.jsonl"; out = []; n = 0
for t in rows(p):
    rep = list(t["meta"].get("replaces") or [])
    for r in list(rep):
        for o in first.get(r, []):
            if o not in rep: rep.append(o); n += 1
    t["meta"]["replaces"] = rep; out.append(t)
if out:
    open(p + ".tmp", "w", encoding="utf-8").write("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in out)); os.replace(p + ".tmp", p)
print("v136 replaces chain: added", n)
