#!/bin/zsh
# Rebuild every open iteration from its finished parts, check each, then style post-processing, merge and pool check.
S=/Users/zhoushengyao/data/work/pipeline
cd /Users/zhoushengyao/data
I=seed_sources/prompt_pool/iterations
for d in v109_long_scale v110_bench_coverage v111_bench_coverage_long v113_videos_long v114_videos v129_bench_coverage2 v130_bench_coverage2_long v137_long_type_balance v138_long_type_balance2 v139_videos_kept_long v140_videos_kept v141_long_type_balance3 v142_videos_kept_long2 v143_videos_kept2 v144_styles4 v145_styles4_long v146_videos_kept_long3 v147_videos_kept3; do
  python3 -I $S/rebuild_iter.py $I/$d
  [ -s $I/$d/tasks.jsonl ] && python3 -I seed_sources/prompt_pool/check_tasks.py $I/$d/tasks.jsonl 2>&1 | tail -1 | cut -c1-45
  rm -f $I/$d/.writing
done
for d in v108_revise_v106_v107 v112_revise_long v115_revise_v109_v113 v116_revise_v111 v123_revise_sol v126_revise_sol2 v128_revise_sol3 v133_revise_new v134_revise_new2 v135_revise_old_pool v136_revise_old_pool2; do
  [ -d $I/$d ] || continue
  python3 -I $S/rebuild_iter.py $I/$d --revise
  [ $d = v136_revise_old_pool2 ] && python3 -I $S/fix_replaces.py
  [ -s $I/$d/tasks.jsonl ] && python3 -I seed_sources/prompt_pool/check_tasks.py $I/$d/tasks.jsonl 2>&1 | tail -1 | cut -c1-45
done
$S/style_merge.sh
