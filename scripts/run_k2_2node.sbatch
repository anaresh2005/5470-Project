#!/bin/bash
# Item 4 Phase 2: Two-straggler 8-GPU (2-node) comparison on Perlmutter.
# Compares ncclAllReduce, existing 1-straggler StragglAR (one-late & one-early),
# and Tyler's 2-straggler interleaved schedule across simultaneous & staggered delays.
# Supports NCCL_P2P_DISABLE=1,NCCL_SHM_DISABLE=1 via --export for 1-port Slingshot runs.
#SBATCH -A m4999_g
#SBATCH -C gpu&hbm40g
#SBATCH -q debug
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH -c 32
#SBATCH --gpus-per-node=4
#SBATCH -t 00:15:00
#SBATCH -J k2_mp8
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source scripts/env.sh
make harness-k2

BYTES=${BYTES:-176160768}
ITERS=${ITERS:-10}
WARMUPS=${WARMUPS:-5}
OUT=${OUT:-results/k2-gpu-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
export MPICH_GPU_SUPPORT_ENABLED=0

{ date -u; git rev-parse HEAD; env | sort | grep -E '^(NCCL_|SLURM_JOB_)' || true; } > "$OUT/metadata.txt"

# Delay pairs (d1,d2) on slow ranks (6,7): simultaneous (20,20), staggered (15,20), (10,20), (0,20),
# plus reversed (20,15) to test one-early labelling on the 1-straggler baseline.
for pair in ${DELAY_PAIRS:-20,20 15,20 10,20 0,20 20,15}; do
  tag="${pair/,/_}"
  srun --gpu-bind=none --cpu-bind=cores build/harness_mp8    "$BYTES" all       "$ITERS" "$pair" "$WARMUPS" 6,7 5470 0 | tee "$OUT/k1-d${tag}.log"
  srun --gpu-bind=none --cpu-bind=cores build/harness_mp8_k2 "$BYTES" generated "$ITERS" "$pair" "$WARMUPS" 6,7 5470 0 | tee "$OUT/k2-d${tag}.log"
done
echo "Results saved to $OUT"
