#!/bin/bash
#SBATCH -A m5408_g
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 4
#SBATCH -t 8:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -J scale-decomp
#SBATCH -o logs/run_all_%j.out
#SBATCH -e logs/run_all_%j.err
# Batch wrapper for run_all.sh (same RUNGS / RATES / TOP_K environment
# variables, exported on the sbatch line):
#   cd /pscratch/sd/r/rsynk/locale/experiments/scale_decomposition && mkdir -p logs
#   sbatch run_all.sbatch
#   RUNGS="p2643 n4571" sbatch --export=ALL,RUNGS run_all.sbatch
# Resumable: finished (rung, rate) pairs are skipped on resubmit.
cd /pscratch/sd/r/rsynk/locale/experiments/scale_decomposition
exec ./run_all.sh
