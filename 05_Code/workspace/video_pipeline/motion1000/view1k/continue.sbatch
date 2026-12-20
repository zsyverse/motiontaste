#!/bin/bash
#SBATCH --partition=gpu_small,gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100_40|a100_80|h200_141|research
#SBATCH --mem=92G
#SBATCH --time=05:30:00
#SBATCH --job-name=zsy_v500
#SBATCH --output=logs/continue-%j.out
# Optional one-card continuation on a Slurm GPU. Never select an unassigned device.
set -eo pipefail
umask 077
root=$PWD
base="$root/work/continuation"
source "$root/../motion200_short_1218_222945/env.sh"
cd "$base/source"
export MT_SLURM_SINGLE=1 MOTION_DUAL_SOURCE="$base/original"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$root/pipeline-src:$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GLOO_SOCKET_IFNAME=lo
unset KEEP_ON_GPU MOTION_BATCH BUDGET MOTION_WAIT_FOR_PACK DEEPSEEK_API_KEY HARNESS_API_KEY
mkdir -p "$base/evidence"
exec 9>"$base/active.lock"
flock -n 9
test -n "$SLURM_JOB_ID"
test -n "$CUDA_VISIBLE_DEVICES"
test ! -e "$base/STOP"
test ! -e "$base/finished.json"
sha256sum --quiet -c files.sha256
(cd "$MOTION_DUAL_SOURCE"; sha256sum --quiet -c files.sha256; sha256sum --quiet -c evidence/dual40.sha256)
python -B -u - <<'PY'
import json, os, torch, transformers, platform
from pathlib import Path
assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
device=torch.cuda.get_device_properties(0)
info={"node":platform.node(),"job":os.environ["SLURM_JOB_ID"],"assigned":os.environ["CUDA_VISIBLE_DEVICES"],
      "model":device.name,"torch":torch.__version__,"transformers":transformers.__version__}
print(json.dumps(info))
Path("../evidence/slot-"+info["job"]+".json").write_text(json.dumps(info))
PY
launch=(python -B -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=1)
episodes="$root/packs/episodes"
if [[ ! -f train/complete.json ]]; then
    "${launch[@]}" train_full.py "$episodes" train
fi
if [[ ! -f heldout/paired.json ]]; then
    "${launch[@]}" eval_full.py "$episodes" train heldout
fi
test -f heldout/paired.json
for variant in base lora; do
    completed="$base/evidence/$variant.done"
    if [[ ! -f "$completed" ]]; then
        python -Bu -m motion1000.view1k.bridge "$variant" --root "$root" --student "$PWD" --local
        result="$root/work/closed/$variant-$SLURM_JOB_ID"
        test -f "$result/scores.json"
        test -f "$result/challenge.json"
        printf '%s\n' "$result" > "$completed"
    fi
done
printf '{"job":"%s"}\n' "$SLURM_JOB_ID" > "$base/finished.json"
echo COMPLETE
