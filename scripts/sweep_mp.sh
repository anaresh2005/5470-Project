#!/bin/bash
# Run inside a 1-node (RANKS=4) or 2-node (RANKS=8) Perlmutter allocation.
# Default sizes (84 KiB, 10.5 MiB, 42 MiB, 168 MiB) are multiples of 84 bytes,
# so the exact same sizes work on both 4 GPUs (div by 12) and 8 GPUs (div by 28).
set -euo pipefail
cd "$(dirname "$0")/.."
RANKS=${RANKS:-8}
BIN="build/harness_mp${RANKS}"
DEFAULT_STRAGGLERS=$([ "$RANKS" -eq 4 ] && echo "3 0" || echo "$((RANKS - 1)) 0")
OUT=${OUT:-results/mp${RANKS}-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
export MPICH_GPU_SUPPORT_ENABLED=0
{
  date -u
  git rev-parse HEAD
  git status --short
  nvidia-smi
  nvcc --version
  env | sort | grep -E '^(NCCL_|CUDA_VISIBLE_DEVICES|SLURM_JOB_ID|SLURM_JOB_NODELIST)=' || true
} > "$OUT/metadata.txt" 2>&1
for bytes in ${SIZES:-86016 11010048 44040192 176160768}; do
  for delay in ${DELAYS:-0 1 5 20}; do
    for gpu in ${STRAGGLERS:-$DEFAULT_STRAGGLERS}; do
      log="$OUT/b${bytes}-d${delay}-g${gpu}.log"
      srun --gpu-bind=none --cpu-bind=cores "$BIN" \
        "$bytes" all "${ITERS:-10}" "$delay" "${WARMUPS:-5}" "$gpu" "${SEED:-5470}" | tee "$log"
    done
  done
done
python3 harness/report.py "$OUT"/*.log --out "$OUT/summary"
echo "Results saved to $OUT"
