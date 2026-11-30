#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu&hbm40g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH -c 32
#SBATCH --gpus-per-node=4
#SBATCH -t 00:20:00
#SBATCH -J sweep_mp4
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source scripts/env.sh
make build/harness_mp4
RANKS=4 bash scripts/sweep_mp.sh
