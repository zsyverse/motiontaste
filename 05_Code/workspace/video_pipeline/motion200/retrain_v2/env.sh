cd "$HOME/motion200_1217"
source env.sh
cd retrain_v2
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=false
export TMPDIR=/tmp
