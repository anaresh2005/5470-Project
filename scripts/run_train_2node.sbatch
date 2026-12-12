#!/bin/bash
# 8-GPU (2-node) training benchmark (MODEL=vit_b_16 by default) (stock NCCL vs. compiled StragglAR).
# Uses NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 by default to emulate an 8-node 1-port Slingshot cluster.
#SBATCH -A m4999_g
#SBATCH -C gpu&hbm40g
#SBATCH -q debug
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH -c 32
#SBATCH --gpus-per-node=4
#SBATCH -t 00:15:00
#SBATCH -J train_mp8
#SBATCH -o logs/%x-%j.out
set -euo pipefail

source scripts/env.sh
make train-lib
module load pytorch

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=${MASTER_PORT:-29507}
export LD_LIBRARY_PATH="${NCCL_HOME}/lib:${LD_LIBRARY_PATH:-}"
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_SHM_DISABLE=${NCCL_SHM_DISABLE:-1}

MODEL=${MODEL:-vit_b_16}
OUT=${OUT:-results/train-${MODEL}-slingshot}
mkdir -p "$OUT"
{ date -u; git rev-parse HEAD; echo "MODEL=$MODEL"; env | sort | grep -E '^(NCCL_|SLURM_JOB_|MASTER_)'; } > "$OUT/metadata.txt"

for delay in ${DELAYS:-0 30}; do
  srun --gpu-bind=none --cpu-bind=cores python3 train/bench_train.py \
    --model "$MODEL" --batch-size "${BATCH_SIZE:-32}" --steps "${STEPS:-15}" --warmups "${WARMUPS:-5}" \
    --delay-ms "$delay" --slow-rank "${SLOW_RANK:-7}" | tee "$OUT/d${delay}.log"
done
echo "Results saved to $OUT"
