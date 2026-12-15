#!/bin/zsh
# Rebuild the style iterations from finished parts, post-process, merge, check the pool. Run from anywhere.
S=/Users/zhoushengyao/data/work/pipeline
cd /Users/zhoushengyao/data
I=seed_sources/prompt_pool/iterations
for d in v117_bench_styles v118_bench_styles_s4 v119_bench_styles_long v120_related_styles v121_related_styles_long v124_styles2 v125_styles2_long v131_styles3 v132_styles3_long; do
  python3 -I $S/rebuild_iter.py $I/$d
done
python3 -I $S/rebuild_iter.py $I/v122_revise_styles --revise
# main-session drops (sensitive topic): remove from tasks.jsonl before checking
python3 -I - <<'P'
import json,os
DROP={'pp-v117-0671','pp-v117-0671r'}
for d in ['v117_bench_styles','v122_revise_styles']:
    p=f'seed_sources/prompt_pool/iterations/{d}/tasks.jsonl'
    rows=[l for l in open(p,encoding='utf-8') if json.loads(l)['task_id'] not in DROP]
    open(p+'.tmp','w',encoding='utf-8').write(''.join(rows)); os.replace(p+'.tmp',p)
P
for d in v117_bench_styles v118_bench_styles_s4 v119_bench_styles_long v120_related_styles v121_related_styles_long v124_styles2 v125_styles2_long v131_styles3 v132_styles3_long v122_revise_styles; do
  python3 -I $S/style_post.py $I/$d
  rm -f $I/$d/.writing
done
python3 -I seed_sources/prompt_pool/merge_pool.py 2>&1 | tail -1 | cut -c1-200
python3 -I seed_sources/prompt_pool/check_tasks.py seed_sources/prompt_pool/pool.jsonl --output-dir $S/poolchk 2>&1 | tail -1 | cut -c1-60
