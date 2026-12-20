#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_previews
#SBATCH --output=logs/preview-%j.out
#SBATCH --cpus-per-task=32
#SBATCH --mem=52G
#SBATCH --time=01:35:00
set -eo pipefail
umask 077
root=$PWD
first=$1
last=$2
id=$(printf 'preview-%04d-%04d' "$first" "$last")
out="$root/exports/previews"
mkdir -p "$out"
test ! -e "$out/$id.tar.gz"
encoder=$("$root/../envs/servorua/bin/python" -B -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
work=$(mktemp -d /tmp/motion-gallery.XXXXXXXX)
trap 'if [[ "$work" == /tmp/motion-gallery.* ]]; then rm -rf -- "$work"; fi' EXIT
module load apps/python/3.11.8
source "$root/runtime/venv/bin/activate"
cd "$root/pipeline-src"
python -Bu -m motion1000.view1k.make_previews "$root" "$work/set" "$first" "$last" \
    --ffmpeg "$encoder" --workers "$((SLURM_CPUS_PER_TASK/3))"
cd "$work/set"
tar -cf - gallery videos receipts | gzip -1 > "$work/$id.tar.gz"
gzip -t "$work/$id.tar.gz"
mv "$work/$id.tar.gz" "$out/$id.tar.gz"
cd "$out"
sha256sum "$id.tar.gz" | tee "$id.tar.gz.sha256"
du -h "$id.tar.gz"
echo COMPLETE
