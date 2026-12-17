#!/usr/bin/env bash
# One local rank. A distinct --run preserves previous adapters and evidence.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
export OMP_NUM_THREADS=4 NCCL_SOCKET_IFNAME=lo
exec uv run --no-sync python -m torch.distributed.run --nproc_per_node=1 \
  --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-19514}" -m cursing.train "$@"
