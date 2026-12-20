#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_film20
#SBATCH --output=logs/films-%j.out
#SBATCH --cpus-per-task=18
#SBATCH --mem=22G
#SBATCH --time=01:45:00
set -euo pipefail
umask 077
id=$1
shift
[[ "$id" =~ ^series-[a-z0-9]+$ ]] || exit 2
root=$PWD
test ! -e "$root/gallery/$id"
enc=$("$root/../../envs/servorua/bin/python" -B -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
module load apps/python/3.11.8
source "$root/runtime/venv/bin/activate"
cd "$root/pipeline-src"
python3 -Bu -m motion1000.singleturn.filmstrip "$root" "$root/gallery/$id" --ffmpeg "$enc" --workers 6 --ranges "$@"
