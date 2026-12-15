#!/bin/bash
# 给正在跑的批次再加几路 Codex：./add_runners.sh <批次名> <任务 jsonl（相对本目录）> <加几路>
cd ~/motiontaste/server_bundle_all_20261211 || exit 1
T="$(pwd)/$2"; cd work/pipeline
RENDER_PORT=8766 PYTHONDONTWRITEBYTECODE=1 nohup setsid $HOME/miniconda3/bin/python3 make_contract_batch.py "$1" "$T" --no-setup --run "$3" >> "../../video_pipeline/$1.extra.log" 2>&1 < /dev/null &
echo "added $3 runners"
