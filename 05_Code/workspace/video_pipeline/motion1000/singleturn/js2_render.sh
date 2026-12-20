#!/usr/bin/env bash
# Reuse the isolated JS2 renderer, with a private working tree for this batch.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root="$PWD"
batch="${1:?batch name}"
workers="${2:-3}"
[[ "$batch" =~ ^[a-z0-9-]+$ && "$workers" =~ ^[1-6]$ ]] || exit 2
src="$(cd -P "$HOME/motiontaste/deepseek_sft_continue" && pwd)"
export MT_RUNTIME="$src/runtime" MT_RENDER_ID="js2-$batch-$$"
export MT_MODS="$(readlink -f "$src/work/src/node_modules")"
test -d "$MT_MODS"
test -s "$root/attempts/$batch.json"
test -x "$MT_RUNTIME/usr/bin/bwrap"
export MT_TMP="$(mktemp -d /tmp/mt-film-work.XXXXXXXX)"
trap 'if [[ "$MT_TMP" == /tmp/mt-film-work.* ]]; then rm -rf -- "$MT_TMP"; fi' EXIT
export PATH="$MT_TMP/bin:$HOME/motiontaste/serve/mc/bin:$PATH"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 RENDER_CONCURRENCY=1
export CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
unset DEEPSEEK_API_KEY HARNESS_API_KEY HARNESS_BASE_URL NODE_OPTIONS
exec 9>"$root/logs/$batch.lock"
flock -n 9 || exit 1
cp -a "$src/work/bin" "$src/work/src" "$MT_TMP/"
cp "$root"/{render_batch,single_response,build,prompts}.py "$MT_TMP/src/motion1000/singleturn/"
cd "$MT_TMP/src"
export PYTHONPATH="$PWD"
node -v
python -Bu -m motion1000.singleturn.render_batch "$root/attempts/$batch.json" "$root/results/$batch" --workers "$workers"
