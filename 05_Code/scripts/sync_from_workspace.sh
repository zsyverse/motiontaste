#!/bin/bash
# 把本机数据工作区（默认 ~/data）里的代码和说明同步到本仓库，不带数据、产物和密钥。
#   用法：bash 05_Code/scripts/sync_from_workspace.sh [工作区路径]
# 同步后目录对应关系：
#   <工作区>/{README,ARCHITECTURE,DATA_INVENTORY}.md、video_pipeline、work/pipeline、eval、
#   seed_sources、dataset（只有说明）、sft_data_*（说明和脚本）、server_bundle_*（脚本） -> 05_Code/workspace/
#   <工作区>/paper   -> 08_Paper_Writing/motiontaste_acl/
#   <工作区>/reports -> 10_Weekly_Reports/
set -euo pipefail
SRC="${1:-$HOME/data}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WS="$REPO/05_Code/workspace"
mkdir -p "$WS"

# 只收代码和文本说明；单个文件超过 1 MB 的不收
CODE=(--include='*/' --include='*.py' --include='*.sh' --include='*.md' --include='*.mjs'
      --include='*.ts' --include='*.tsx' --include='*.css' --include='package.json'
      --include='package-lock.json' --include='tsconfig.json' --include='.gitignore')
COMMON=(-a --prune-empty-dirs --delete --delete-excluded --max-size=1m
        --exclude='.env*' --exclude='node_modules/' --exclude='__pycache__/' --exclude='.cache/' --exclude='.remotion/'
        --exclude='out/' --exclude='trace/' --exclude='.DS_Store')

# 顶层说明
rsync -a "$SRC"/README.md "$SRC"/ARCHITECTURE.md "$SRC"/DATA_INVENTORY.md "$WS"/

# 生成流水线：pipeline / harness / renderer + 配置；不收各批次和试跑工程的工作区
rsync "${COMMON[@]}" --exclude='/batch_*' --exclude='/project_*' \
  "${CODE[@]}" --include='/pipeline_overview.png' --exclude='*' \
  "$SRC"/video_pipeline/ "$WS"/video_pipeline/

# 造数据、审稿、修改脚本；不收任务列表、作业说明和日志（agyq/ 等）
rsync "${COMMON[@]}" --exclude='/agyq/' --exclude='/poolchk/' --exclude='/subq/' \
  "${CODE[@]}" --exclude='*' \
  "$SRC"/work/pipeline/ "$WS"/work/pipeline/

# 评测标准和评分脚本
rsync "${COMMON[@]}" "${CODE[@]}" --exclude='*' "$SRC"/eval/ "$WS"/eval/

# 素材来源和任务池：脚本、规范、小的对照表；不收抓取结果、任务池本体、审稿记录、素材
rsync "${COMMON[@]}" --exclude='/crawl_v*/' --exclude='/taxonomy_refs/' \
  --exclude='/prompt_pool/assets/' --exclude='/prompt_pool/audit/' --exclude='/prompt_pool/iterations/' \
  --exclude='/prompt_pool/by_category/' --exclude='/prompt_pool/ref_videos/' --exclude='/prompt_pool/check_report_pool.md' \
  "${CODE[@]}" --include='/sources.json' --include='/stats.json' \
  --include='/prompt_pool/*.tsv' --include='/prompt_pool/style_variants.json' \
  --include='/prompt_pool/names_registry.txt' --exclude='*' \
  "$SRC"/seed_sources/ "$WS"/seed_sources/

# 数据集：只收说明（任务本体不进 git）
rsync "${COMMON[@]}" --include='*/' --include='*.md' --exclude='*' "$SRC"/dataset/ "$WS"/dataset/

# 训练样本：说明和整理脚本（样本本体在 Hugging Face）
for d in "$SRC"/sft_data_*/; do
  rsync "${COMMON[@]}" --include='*.md' --include='*.py' --exclude='*' "$d" "$WS/$(basename "$d")"/
done

# 服务器上跑批用的脚本（只收顶层，其余是上面各目录的副本）
for d in "$SRC"/server_bundle_*/; do
  rsync "${COMMON[@]}" --include='/*.sh' --include='/*.py' --include='/*.md' --exclude='*' "$d" "$WS/$(basename "$d")"/
done

# 论文源文件；不收编译产物和旧稿
rsync -a --prune-empty-dirs --delete --delete-excluded \
  --exclude='out/' --exclude='archive/' --exclude='.build/' --exclude='__pycache__/' --exclude='.DS_Store' \
  "$SRC"/paper/ "$REPO"/08_Paper_Writing/motiontaste_acl/

# 周报
rsync -a --include='*.md' --exclude='*' "$SRC"/reports/ "$REPO"/10_Weekly_Reports/

echo "同步完成：$SRC -> $REPO"
