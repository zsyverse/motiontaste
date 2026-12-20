#!/bin/bash
# One epoch over the disposable 24-video diagnostic split using the unchanged trainer.
set -euo pipefail
umask 077
root="$PWD"
archive="$root/trial32.tar.gz"
expected="${1:?pass the SHA256 of the verified diagnostic pack}"
echo "$expected  $archive" | sha256sum -c -
out="$root/run-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -m 700 "$out"
run="$(mktemp -d /tmp/view1k-test.XXXXXXXX)"
trap 'if [[ "$run" == /tmp/view1k-test.* ]]; then rm -rf -- "$run"; fi' EXIT
tar -xzf "$archive" --no-same-owner -C "$run"
cd "$run"
export PATH="$HOME/motiontaste/serve/mc/bin:$PATH"
export PYTHONPATH="$root/deps" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
export QWEN_BASE=/data/models/Qwen3.5-9B
export CUDA_VISIBLE_DEVICES=4,7 MOTION_BACKEND=gloo GLOO_SOCKET_IFNAME=lo
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset BUDGET MOTION_WAIT_FOR_PACK MOTION_BATCH KEEP_ON_GPU
echo "Diagnostic results $out"
python -B - <<'PY'
from pathlib import Path
import hashlib,json,subprocess
def read(name):return json.loads(Path("data",name+".json").read_text())
meta,split,proof=read("pack"),read("split"),read("verified")
assert meta["trial"] and meta["size"]==proof["size"]==32
assert len(split["train"])==24 and len(split["val"])==8 and not set(split["train"]) & set(split["val"])
for name,sha in read("images").items():
    assert hashlib.sha256(Path("pack/images",name).read_bytes()).hexdigest()==sha
gpus=subprocess.check_output(["nvidia-smi","-i","4,7","--query-gpu=index,memory.free,utilization.gpu",
                              "--format=csv,noheader,nounits"],text=True)
print(gpus)
free={int(line.split(",")[0]):int(line.split(",")[1]) for line in gpus.splitlines()}
if set(free)!={4,7} or min(free.values())<34500:
    raise RuntimeError("The designated GPUs do not currently have enough free memory.")
PY
torchrun --standalone --nnodes=1 --nproc-per-node=2 train_v3.py 2>&1 | tee "$out/train.log"
test -s results/agent/metrics.json
cp results/agent/{metrics,supervision,base_val,v3_val}.json "$out/"
cp data/{stats,split,verified}.json "$out/"
sha256sum train_v3.py encode_v3.py model.py lowmem.py > "$out/code.sha256"
if [[ "${2:-}" = --predict ]]; then
    bash "$root/predict_pair.sh" results/agent/adapter "$out/predictions"
fi
echo "Diagnostic complete. The temporary model weights will be removed."
