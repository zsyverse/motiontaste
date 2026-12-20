#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_delivery
#SBATCH --output=logs/delivery-%j.out
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=02:30:00
set -eo pipefail
umask 077
root="$PWD"
count="${1:-1500}"
name="trajectories-$count"
out="$root/exports/stage-$SLURM_JOB_ID"
mkdir -p "$out"
test ! -e "$root/exports/$name"
module load apps/python/3.11.8
source "$root/runtime/venv/bin/activate"
cd "$root/pipeline-src"
python -B -u -m motion1000.view1k.publish "$root/data" "$root/packs/episodes" "$out/$name" --count "$count"
cd "$out/$name"
find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
cd "$out"
tar -cf - "$name" | gzip -1 > "$name.tar.gz"
gzip -t "$name.tar.gz"
tar -tzf "$name.tar.gz" | awk -v n="$count" '/\/out\/final.mp4$/ {c+=1} END {print c,"MP4";exit(c!=n)}'
sha256sum "$name.tar.gz" > "$name.tar.gz.sha256"
mv -T "$name" "../$name"
mv "$name.tar.gz" "$name.tar.gz.sha256" ..
echo "VERIFIED $root/exports/$name"
