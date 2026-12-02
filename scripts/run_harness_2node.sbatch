#!/bin/bash
# Two-node (8-GPU) multi-process correctness and timing run on Perlmutter.
# Submit from the repo root after `source scripts/env.sh && make harness-mp`:
#   sbatch scripts/run_harness_2node.sbatch [bytes] [alg] [iters] [delay_ms] [warmups] [slow_rank] [seed]
# Note: for 8 GPUs, bytes must be divisible by 28 (= 4 * (8 - 1)). Default 14680064 = 14 MiB.
#SBATCH -A m4999_g
#SBATCH -C gpu&hbm40g
#SBATCH -q debug
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH -c 32
#SBATCH --gpus-per-node=4
#SBATCH -t 00:15:00
#SBATCH -J harness_mp8
#SBATCH -o logs/%x-%j.out

set -euo pipefail

BIN=${BIN:-build/harness_mp8}
BYTES=${1:-14680064}
ALG=${2:-all}
ITERS=${3:-10}
DELAY=${4:-5}
WARMUPS=${5:-5}
SLOW_RANK=${6:-7}
SEED=${7:-5470}
TOPO=${8:-0}

source scripts/env.sh

export MPICH_GPU_SUPPORT_ENABLED=0

echo "commit: $(git rev-parse --short HEAD)"
echo "job: $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
echo "args: bytes=$BYTES alg=$ALG iters=$ITERS delay=$DELAY warmups=$WARMUPS slow_rank=$SLOW_RANK seed=$SEED topo=$TOPO"

# Every process must see all 4 node GPUs; harness_mp8 binds each process to its closest GPU.
srun --gpu-bind=none --cpu-bind=cores "$BIN" \
  "$BYTES" "$ALG" "$ITERS" "$DELAY" "$WARMUPS" "$SLOW_RANK" "$SEED" "$TOPO"
