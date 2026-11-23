#!/bin/bash
#SBATCH -A m5408_g
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH -t 2:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -J locale-sra50-config
#SBATCH -o slurm_logs/sra50_config_%j.out
#SBATCH -e slurm_logs/sra50_config_%j.err

# Build + search one dense config on sra50v2 on a single GPU node: the first
# rate builds the index, later rates reuse it.
#   CONFIG=configs/sra50/perlmutter_locale_<id>_sra50v2.yaml sbatch slurm_scripts/perlmutter_sra50_config.sbatch
# (CONFIG must be on the same line as sbatch, or exported.)
set -euo pipefail
cd /pscratch/sd/r/rsynk/locale/benchmark
: "${CONFIG:?set CONFIG=<config.yaml>}"
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
read -r -a RATE_LIST <<<"${RATES:-0.0 0.05 0.1}"
for rate in "${RATE_LIST[@]}"; do
    echo "=== $CONFIG @ mutation_rate $rate  ($(date)) ==="
    srun --unbuffered -N1 -n1 --gpus-per-node=4 --cpus-per-task=128 \
        uv run python scripts/run_benchmark.py --config "$CONFIG" --mutation_rate "$rate" --num_shards 1
done
echo "=== done ($(date)) ==="
