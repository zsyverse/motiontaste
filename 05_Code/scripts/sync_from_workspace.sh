#!/bin/bash
# 把本机数据工作区（默认 ~/data）里现在还在用的代码、说明、评测数据和任务划分同步到本仓库。
# 不带：训练样本（在 Hugging Face）、各批次工作区和成片、任务池本体、node_modules、.env。
#   用法：bash 05_Code/scripts/sync_from_workspace.sh [工作区路径]
# 目录对应：<工作区>/X -> 05_Code/workspace/X（结构不变，脚本按相对位置互相找）
#           <工作区>/paper -> 08_Paper_Writing/motiontaste_acl/    <工作区>/reports -> 10_Weekly_Reports/
set -euo pipefail
SRC="${1:-$HOME/data}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WS="$REPO/05_Code/workspace"
mkdir -p "$WS"

COMMON=(-a --prune-empty-dirs --delete --delete-excluded
        --exclude='.env*' --exclude='node_modules/' --exclude='__pycache__/' --exclude='.cache/'
        --exclude='.remotion/' --exclude='.DS_Store')

# 顶层说明
rsync -a "$SRC"/README.md "$SRC"/ARCHITECTURE.md "$SRC"/DATA_INVENTORY.md "$WS"/

# ---- 生成流水线（现行：分阶段 run_v2 + 智能体执行框架 harness）----
# 不收只有旧的逐镜头流程（run_v1）才用的模块，也不收各批次和试跑工程的工作区
rsync "${COMMON[@]}" \
  --exclude='/batch_*' --exclude='/project_*' \
  --exclude='/pipeline/run_v1.py' --exclude='/pipeline/shot_coder.py' --exclude='/pipeline/preview.py' \
  --exclude='/pipeline/storyboard.py' --exclude='/pipeline/batch_run.py' --exclude='/pipeline/export_samples.py' \
  --include='/pipeline/' --include='/pipeline/*.py' \
  --include='/harness/' --include='/harness/*.py' \
  --include='/renderer/' --include='/renderer/**' \
  --include='/README.md' --include='/tsconfig.json' --include='/.gitignore' --include='/pipeline_overview.png' \
  --exclude='*' \
  "$SRC"/video_pipeline/ "$WS"/video_pipeline/
# package.json：本机那份没有列依赖（依赖是直接装在 node_modules 里的），用服务器包里锁定版本的那份
PKG=$(ls -d "$SRC"/server_bundle_*/video_pipeline/package.json | tail -1)
cp "$PKG" "$WS"/video_pipeline/package.json

# ---- 造训练数据、维护任务的脚本 ----
P="$SRC"/work/pipeline
mkdir -p "$WS"/work/pipeline
rsync -a --delete --delete-excluded \
  --include='make_contract_batch.py' --include='contract_tools.py' --include='trajectory_tools.py' \
  --include='codex_render_server.py' --include='sample_tasks.py' --include='make_sft_queue.py' \
  --include='reset_usage_limit_failed.sh' \
  --include='make_review_unreviewed.py' --include='make_revise_unreviewed.py' --include='make_bench_review.py' \
  --include='collect_revisions.py' --include='make_v2c_canvas.py' --include='cx_run.sh' \
  --include='review_unreviewed.sh' --include='revise_unreviewed.sh' --include='bench_revise.sh' \
  --include='tasks_codex_astra_*.jsonl' \
  --exclude='*' \
  "$P"/ "$WS"/work/pipeline/
# 服务器上跑批的脚本和说明
for d in "$SRC"/server_bundle_*/; do
  rsync "${COMMON[@]}" --include='/*.sh' --include='/*.py' --include='/*.md' \
    --include='/work/' --include='/work/pipeline/' --include='/work/pipeline/README_DATAGEN.md' \
    --exclude='*' "$d" "$WS/$(basename "$d")"/
done

# ---- 评测 ----
rsync "${COMMON[@]}" --include='*.py' --include='*.md' --exclude='*' "$SRC"/eval/ "$WS"/eval/

# ---- 数据集：测试集、验证集、训练任务（任务 = 提示词 + 画布 + 核对项，不是训练样本）----
# by_* 子目录和 *_t2v_i2v / *_v2c 文件是同一批任务的另一种切法，不收
rsync "${COMMON[@]}" \
  --exclude='by_*/' --exclude='/train/**_t2v_i2v.jsonl' --exclude='/train/**_v2c.jsonl' \
  --include='*/' --include='*.md' --include='*.jsonl' --include='*.tsv' --include='*.txt' --exclude='*' \
  "$SRC"/dataset/ "$WS"/dataset/

# ---- 测试集和验证集用到的图片（I2V）和参考视频（V2C），路径与任务里写的一致 ----
LIST="$(mktemp)"
python3 -I - "$SRC" > "$LIST" <<'PY'
import os, re, sys
src = sys.argv[1]
pat = re.compile(r'"((?:assets|work/refs)/[^"]+\.(?:png|jpg|jpeg|webp|svg|gif|mp4|webm|mov))"')
seen = set()
for f in ("dataset/benchmark/benchmark_400_all.jsonl", "dataset/val/val_holdout_500_all.jsonl"):
    for line in open(os.path.join(src, f), encoding="utf-8"):
        for p in pat.findall(line):
            q = p if p.startswith("work/") else "seed_sources/prompt_pool/" + p   # 图片路径相对于任务池目录
            if q not in seen and os.path.exists(os.path.join(src, q)):
                seen.add(q)
                print(q)
PY
find "$WS"/work/refs "$WS"/seed_sources/prompt_pool/assets -type f -delete 2>/dev/null || true
rsync -a --files-from="$LIST" "$SRC"/ "$WS"/
rm -f "$LIST"

# ---- 任务池：只收划分脚本（及它导入的模块）、规范和对照表；任务池本体和审稿记录不收 ----
PP="$SRC"/seed_sources/prompt_pool
find "$WS"/seed_sources -maxdepth 2 -type f -delete 2>/dev/null || true
mkdir -p "$WS"/seed_sources/prompt_pool
rsync -a "$SRC"/seed_sources/README.md "$SRC"/seed_sources/taxonomy.md "$SRC"/seed_sources/label.py "$WS"/seed_sources/
rsync -a "$PP"/build_training_splits.py "$PP"/curate_8k.py "$PP"/organize_pool.py "$PP"/duration_rules.py \
  "$PP"/pool_io.py "$PP"/check_tasks.py "$PP"/style_variants.json \
  "$PP"/DATA_CARD.md "$PP"/SPEC.md "$PP"/pool_stats.md \
  "$PP"/split_frozen_20261211.tsv "$PP"/v2c_canvas.tsv "$PP"/licence_overrides.tsv "$PP"/withdrawn.tsv \
  "$WS"/seed_sources/prompt_pool/

# ---- 训练样本：只收说明和整理脚本（样本本体在 Hugging Face）----
for d in "$SRC"/sft_data_*/; do
  rsync "${COMMON[@]}" --include='*.md' --include='*.py' --exclude='*' "$d" "$WS/$(basename "$d")"/
done

# ---- 论文源文件（不收编译产物和旧稿）、周报 ----
rsync -a --prune-empty-dirs --delete --delete-excluded \
  --exclude='out/' --exclude='archive/' --exclude='.build/' --exclude='__pycache__/' --exclude='.DS_Store' \
  "$SRC"/paper/ "$REPO"/08_Paper_Writing/motiontaste_acl/
rsync -a --include='*.md' --exclude='*' "$SRC"/reports/ "$REPO"/10_Weekly_Reports/

echo "同步完成：$SRC -> $REPO"
