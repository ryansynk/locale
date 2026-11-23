#!/bin/bash
#SBATCH -A m5408
#SBATCH -C cpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH -t 12:00:00
#SBATCH --ntasks-per-node=1
#SBATCH -c 256
#SBATCH -J locale-sra4571-mmseqs
#SBATCH -o slurm_logs/sra4571_mmseqs_%j.out
#SBATCH -e slurm_logs/sra4571_mmseqs_%j.err

# MMseqs2 alignment baseline on sra4571 at every eval mutation rate, over ONE
# database of all 4571 accessions' contigs (~296 GB of FASTA;
# src/mmseqs2_index.py). Single CPU node: MMseqs2Index has no merge_shards
# and the binary is not an MPI build, so --num_shards 1 is the only path.
# The first rate builds indexes/sra4571/mmseqs/ (createdb + createindex);
# everything after reuses the index.
#
# Order: accuracy searches at every rate first, the timed search last, so a
# timeout loses only the timing and the index + accuracy parquets survive
# (a resubmission with TIMING=1 RATES="" then redoes just the timing). A
# timed run (--do_timing, 5 searches, first discarded) writes
# mut0.00.timing.parquet INSTEAD of the accuracy parquet, which is why rate
# 0.0 is searched twice. Every search streams the ~2.3 TB index from
# Lustre (it does not fit the 512 GB page cache), so the timed runs are
# all cold and the average is an honest cold-cache number.
#
# Estimate, scaled ~12x from the sra500 job (58834013: createdb 12 min,
# createindex 8 min, 80 s per 500-query search): createdb 2.5-3 h
# (single-threaded parse), createindex 1.5-2 h, then 8 searches of 1000
# queries at 20-40 min each -> ~7-10 h end to end. 12 h (shorter jobs backfill
# sooner) covers it; worst case only the trailing timing run is cut off.
# Results: results/sra4571/mmseqs/default/mut<rate>.parquet (+ mut0.00.timing.parquet).
#
#   sbatch slurm_scripts/perlmutter_sra4571_mmseqs.sbatch                # all rates + timing
#   TIMING=0 sbatch slurm_scripts/perlmutter_sra4571_mmseqs.sbatch       # accuracy only
#   RATES="0.0" sbatch slurm_scripts/perlmutter_sra4571_mmseqs.sbatch    # build + rate 0 + timing
#   TIMING=1 RATES="" sbatch slurm_scripts/perlmutter_sra4571_mmseqs.sbatch  # timing only, index exists
set -euo pipefail

cd /pscratch/sd/r/rsynk/locale/benchmark
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1
export PATH=/pscratch/sd/r/rsynk/mmseqs/bin:$PATH

CONFIG=configs/sra4571/perlmutter_mmseqs2_sra4571.yaml
BUNDLE=/pscratch/sd/r/rsynk/locale-data/constructed/sra4571/bundle
# ${RATES-...}: RATES="" (set but empty) means no accuracy searches, timing only.
read -r -a RATE_LIST <<<"${RATES-0.0 0.05 0.1}"

n_accs=$(grep -c . "$BUNDLE/accs.txt")
n_found=$(uv run python -c "from pathlib import Path; print(len(list(Path('$BUNDLE/logan_accessions').rglob('*.contigs.fa'))))")
echo "logan_accessions: $n_found contigs for $n_accs accessions"
[ "$n_found" -eq "$n_accs" ] || { echo "contig count mismatch; aborting" >&2; exit 1; }

for rate in "${RATE_LIST[@]}"; do
    echo "=== mmseqs @ mutation_rate $rate  ($(date)) ==="
    # --num_shards 1 keeps run_benchmark on the single-node build path.
    srun --unbuffered -N1 -n1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
      uv run python scripts/run_benchmark.py --config "$CONFIG" --mutation_rate "$rate" --num_shards 1
done

if [ "${TIMING:-1}" = "1" ]; then
    echo "=== mmseqs timing @ mutation_rate 0.0  ($(date)) ==="
    srun --unbuffered -N1 -n1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
      uv run python scripts/run_benchmark.py --config "$CONFIG" --mutation_rate 0.0 --num_shards 1 --do_timing true
fi

uv run python scripts/print_results.py results/sra4571 "$BUNDLE/queries_mut0.00.parquet" "$BUNDLE/accs.txt" || true
