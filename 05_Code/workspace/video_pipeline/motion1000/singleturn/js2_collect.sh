#!/usr/bin/env bash
# JS2 is a direct CPU job. The inherited meter uses SLURM_JOB_ID as the inbox name.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
top="$PWD"
batch="${1:?batch}"
hash="${2:?pinned queue}"
op="${3:?check, collect, export}"
[[ "$batch" =~ ^agent-[0-9]+$ && "$hash" =~ ^[0-9a-f]{64}$ ]] || exit 2
src="$(cd -P "$HOME/motiontaste/deepseek_sft_continue" && pwd)"
export MT_RUNTIME="$src/runtime" MT_MODS="$(readlink -f "$src/work/src/node_modules")"
export MT_TMP="$(mktemp -d /tmp/mt-producer-work.XXXXXXXX)"
export SLURM_JOB_ID="js2-$batch-${MT_TMP##*.}"
inbox="/tmp/zsy-motion-inbox-$SLURM_JOB_ID"
mkdir -m 700 "$inbox"
trap 'rm -f -- "$inbox/key";rmdir -- "$inbox" || :;if [[ "$MT_TMP" == /tmp/mt-producer-work.* ]];then rm -rf -- "$MT_TMP";fi' EXIT
test -d "$MT_MODS"
test -x "$MT_RUNTIME/usr/bin/bwrap"
unset DEEPSEEK_API_KEY HARNESS_API_KEY HARNESS_BASE_URL NODE_OPTIONS
export PATH="$MT_TMP/bin:$HOME/motiontaste/serve/mc/bin:$PATH" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 RENDER_CONCURRENCY=1
export CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
cp -a "$src/work/bin" "$src/work/src" "$MT_TMP/"
cp "$top"/{build,prompts,single_response,collect_agent,agent_snapshot}.py "$MT_TMP/src/motion1000/singleturn/"
export MT_ROOT="$top/$batch"
test -d "$MT_ROOT/data"
cd "$MT_TMP/src"
export PYTHONPATH="$PWD"
node -v
case "$op" in
 check) python -Bu -m motion1000.singleturn.collect_agent "$batch" "$hash" --cap 1 --check ;;
 collect) python -Bu -m motion1000.singleturn.collect_agent "$batch" "$hash" --workers "${4:?worker count}" --cap "${5:?cap in CNY}" ;;
 export) export MT_ROOT="$top";python -Bu -m motion1000.singleturn.agent_snapshot "$batch" "$hash" --workers 4 ;;
 *) exit 2 ;;
esac
