#!/bin/bash
#SBATCH --partition=gpuh200
#SBATCH --gres=gpu:h200:8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=768g
#SBATCH --time=6:00:00
#SBATCH --job-name=locale-sra500-dedup
#SBATCH --output=/data/synkrp/locale/slurm_logs/sra500_dedup_%j.out
#SBATCH --error=/data/synkrp/locale/slurm_logs/sra500_dedup_%j.err

# Deduplicated LCP index on sra500v2 (model.encoder.dedup), best fine-tuned
# checkpoint, whole-query search: biowulf_sra500.sbatch with this config as
# the default. That script does everything (contig check, build, index check,
# one search per rate, results table); under dedup its build first hashes
# every chunk on the node's CPUs and embeds only the distinct ones.
#
#   sbatch slurm_scripts/biowulf_sra500_dedup.sbatch                # 3 rates
#   RATES="0.0" sbatch slurm_scripts/biowulf_sra500_dedup.sbatch    # build + clean queries
# Inside a job that already holds the node (from benchmark/):
#   RATES="0.0" bash slurm_scripts/biowulf_sra500_dedup.sbatch
#
# Knobs (env): CONFIG, RATES ("0.0 0.05 0.1"), as in biowulf_sra500.sbatch.
set -euo pipefail

export CONFIG=${CONFIG:-configs/sra500/biowulf_locale_l64hnt015_lcp5_whole_sra500v2_dedup_qwhole.yaml}
# Absolute: sbatch runs a copy of this script from its spool directory.
exec bash /home/synkrp/locale/benchmark/slurm_scripts/biowulf_sra500.sbatch
