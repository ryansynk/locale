#!/bin/bash
#SBATCH --partition=norm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=300g
#SBATCH --time=2:00:00
#SBATCH --job-name=locale-sra4571-dedup
#SBATCH --output=/data/synkrp/locale/slurm_logs/sra4571_dedup_%j.out
#SBATCH --error=/data/synkrp/locale/slurm_logs/sra4571_dedup_%j.err

# Step 0 on Biowulf for a deduplicated index (model.encoder.dedup): hash every
# chunk of sra4571 on CPUs (--stage dedup), write dedup.npz (the mask of
# distinct chunks and each accession's chunk count) and shared.parquet under
# <index_dir>/<encoder_label>/, and print how many chunks are distinct. No GPU.
#
# Run it before the embed array and make the array wait for it:
#   dedup=$(sbatch --parsable slurm_scripts/biowulf_sra4571_dedup.sbatch)
#   CONFIG=... NUM_SHARDS=32 sbatch --dependency=afterok:$dedup --array=0-31 \
#     slurm_scripts/biowulf_sra4571_embed.sbatch
# An embed task that finds no dedup.npz runs this same pass itself on its GPU
# node, once per shard.
#
# NUM_SHARDS (default 32) must be the embed array's shard count: a chunk
# belongs to the first accession holding it in the merged index's order, which
# depends on the count, and a mask written for another count is refused.
# Rerunning with dedup.npz present is a no-op ("Dedup already written").
#
# Sizing: sra500 (22.9 GB of contigs, 113 M chunks) hashed in 27 s on 96 CPUs.
# sra4571 is 276 GB, about 1.37 B chunks: roughly 10 min of hashing on 64 CPUs,
# then one np.unique over the hashes. 300 GB is headroom over an estimated
# 100-150 GB peak that has not been measured.
#
# Usage: [CONFIG=... NUM_SHARDS=32] sbatch biowulf_sra4571_dedup.sbatch
set -euo pipefail

# One hashing process per CPU; batch jobs inherit the login shell's soft
# process limit of 1024.
ulimit -u "$(ulimit -Hu)"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/data/$USER/.cache/uv
export UV_PYTHON_INSTALL_DIR=/data/$USER/uv/python
export UV_TOOL_DIR=/data/$USER/uv/tools
export UV_PROJECT_ENVIRONMENT=/data/$USER/venvs/locale
export PYTHONUNBUFFERED=1

cd /home/synkrp/locale/benchmark

CONFIG=${CONFIG:-configs/sra4571/biowulf_locale_l64hnt015_lcp5_whole_sra4571_dedup_qwhole.yaml}
NUM_SHARDS=${NUM_SHARDS:-32}
[ -f "$CONFIG" ] || { echo "no such config: $CONFIG" >&2; exit 1; }
echo "config: $CONFIG  shards: $NUM_SHARDS  node: $(hostname)  cpus: $(nproc)"

# run_benchmark downloads every accession when it finds no contigs, and
# compute nodes have no internet: check with the same rglob it uses.
BUNDLE=/data/synkrp/locale-data/constructed/sra4571/bundle
n_accs=$(grep -c . "$BUNDLE/accs.txt")
n_found=$(uv run --no-sync python -c "from pathlib import Path; print(len(list(Path('$BUNDLE/logan_accessions').rglob('*.contigs.fa'))))")
echo "logan_accessions: rglob finds $n_found contigs for $n_accs accessions"
[ "$n_found" -eq "$n_accs" ] || { echo "contig count mismatch; run biowulf_link_accessions.sh first" >&2; exit 1; }

# Shard 0 is the one process that writes the files.
uv run --no-sync python scripts/run_benchmark.py --config "$CONFIG" \
  --stage dedup --shard 0 --num_shards "$NUM_SHARDS"
