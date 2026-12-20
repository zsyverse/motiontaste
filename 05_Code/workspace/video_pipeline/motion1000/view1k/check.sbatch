#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_viewtest
#SBATCH --output=logs/test-%j.out
#SBATCH --time=00:18:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=15G
source pipeline-src/motion1000/view1k/env.sh
export HARNESS_RENDER_TEST=1 RENDER_CONCURRENCY=1
nproc
nproc --all
taskset -pc $$
node -p 'require("os").availableParallelism()'
echo "Renderer environment checked"
python3 -B -m unittest -b tests.test_view
python3 -B -m unittest -b tests.test_view_render &
view_pid=$!
python3 -B -m unittest -b harness.test_render &
control_pid=$!
wait "$view_pid"
wait "$control_pid"
