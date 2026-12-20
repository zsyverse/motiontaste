#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_pack
#SBATCH --output=logs/pack-%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Run from the experiment root. The processor comes from the original training environment.
set -eo pipefail
umask 077
root="$PWD"
mode="$1"
previous="${2:-}"
trainer="${TRAINER_DIR:-$HOME/motiontaste/motion200_short_1218_222945}"
out="$root/packs/$mode-$SLURM_JOB_ID"
scripts="$root/pipeline-src/motion1000/view1k"
mkdir -p "$root/packs"
harness_python() (
    module load apps/python/3.11.8
    source "$root/runtime/venv/bin/activate"
    cd "$root/pipeline-src"
    export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
    python3 -u -B "$@"
)
processor() (
    source "$trainer/env.sh"
    cd "$out"
    python -B -u "$scripts/qwen_check.py" "$1" --report "$2"
)
if [[ "$mode" = trial ]]; then
    harness_python -m motion1000.view1k.release "$out" --trial --data "$root/data"
elif [[ "$mode" = release ]]; then
    test -s "$previous/data/split.json"
    audit="$root/packs/audit-$SLURM_JOB_ID.jsonl"
    workers=$(( (SLURM_CPUS_PER_TASK + 3) / 4 ))
    harness_python -m motion1000.view1k.audit "$root/data" "$audit" --decode --workers "$workers"
    harness_python -m motion1000.view1k.release "$out" --audit "$audit" --data "$root/data" --warmup "$previous/data/split.json"
    cp "$audit" "$out/data/audit.jsonl"
elif [[ "$mode" = audit ]]; then
    workers=$(( (SLURM_CPUS_PER_TASK + 3) / 4 ))
    harness_python -m motion1000.view1k.audit "$root/data" "$root/packs/sample-$SLURM_JOB_ID.jsonl" \
        --decode --workers "$workers" --sample "${previous:?provide a sample size}"
    exit 0
else
    echo "Expected trial, audit or release"
    exit 2
fi
processor candidates.jsonl processor.json
harness_python -m motion1000.view1k.release "$out" --finalize "$out/processor.json"
for group in train val; do
    processor "data/agent_$group.jsonl" "data/processor_$group.json"
done
for name in train_v3.py model.py encode_v3.py lowmem.py; do
    install -m 600 "$trainer/$name" "$out/$name"
done
harness_python -m motion1000.view1k.verify_pack "$out"
echo "VERIFIED $out"
