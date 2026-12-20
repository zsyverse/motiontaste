#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_full
#SBATCH --output=logs/episode-%j.out
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:40:00
set -eo pipefail
umask 077
root="$PWD"
start="$1"
count="$2"
trainer="${TRAINER_DIR:-$HOME/motiontaste/motion200_short_1218_222945}"
scripts="$root/pipeline-src/motion1000/view1k"
name=$(printf 'full-%04d-%04d' "$((start+1))" "$((start+count))")
mkdir -p "$root/packs/episodes"
tmp="$root/packs/episodes/stage-$SLURM_JOB_ID"
mkdir "$tmp"
work="$tmp/$name"
dest="$root/packs/episodes/$name"
test ! -e "$dest"
(
    module load apps/python/3.11.8
    source "$root/runtime/venv/bin/activate"
    cd "$root/pipeline-src"
    export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
    python3 -B -u -m motion1000.view1k.episodes "$root/data" "$work" --start "$start" --count "$count" \
        --workers "$((SLURM_CPUS_PER_TASK/4))"
)
(
    source "$trainer/env.sh"
    export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
    python -B -u "$scripts/encode_full.py" "$work"
)
test -s "$work/verified.json"
test ! -e "$dest"
tar -C "$tmp" -czf "$dest.tar.gz.pending" "$name"
mv -T "$work" "$dest"
mv "$dest.tar.gz.pending" "$dest.tar.gz"
rmdir "$tmp"
cd "$root/packs/episodes"
sha256sum "$name.tar.gz" | tee "$name.tar.gz.sha256"
echo COMPLETE "$name"
