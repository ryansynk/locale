#!/usr/bin/env bash
# One subset scan (one rung, one mutation rate) across every node of the
# current GPU allocation. Run from inside salloc/sbatch, any directory:
#
#   ./run_rung.sh p541 0.10            # rung name = subsets/<rung>.txt, rate 0.00 / 0.05 / 0.10
#   TOP_K=1000 ./run_rung.sh n4571 0.05
#   DRY=1 ./run_rung.sh p2643 0.00     # rows per shard only, no GPU
#
# The queries come from the bundle that matches the rung (sequences are the
# same in all of them; only relevance columns differ, which the scan never
# reads). Results: results/<rung>/locale@8vqiabk9/exact-subset/top<K>/.
set -euo pipefail
RUNG="${1:?usage: run_rung.sh <rung> <mutation_rate>}"
RATE="${2:?usage: run_rung.sh <rung> <mutation_rate>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DATA=/pscratch/sd/r/rsynk/locale-data/constructed
case "$RUNG" in
  p*)    BUNDLE=$DATA/sra50/bundle ;;
  n541)  BUNDLE=$DATA/sra50_scale/sra500u50/bundle ;;
  n4571) BUNDLE=$DATA/sra50_scale/sra4571/bundle ;;
  *)     echo "unknown rung $RUNG" >&2; exit 1 ;;
esac
QUERIES=$BUNDLE/$(printf 'queries_mut%.2f.parquet' "$RATE")
SUBSET=$HERE/subsets/$RUNG.txt
[ -f "$QUERIES" ] || { echo "missing $QUERIES" >&2; exit 1; }
[ -f "$SUBSET" ] || { echo "missing $SUBSET" >&2; exit 1; }
if [ -z "${SLURM_JOB_ID:-}" ] && [ "${DRY:-0}" != 1 ]; then
  echo "not inside a Slurm allocation" >&2; exit 1
fi
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARGS=(--queries "$QUERIES" --subset "$SUBSET" --results_dir "$HERE/results/$RUNG"
      --mutation_rate "$RATE" --top_k "${TOP_K:-1000}")
if [ "${DRY:-0}" = 1 ]; then
  exec uv run --no-sync --project "$ROOT" python "$HERE/subset_scan.py" "${ARGS[@]}" \
       --num_shards "${SLURM_NNODES:-4}" --dry_run true
fi
mkdir -p "$HERE/logs"
LOG="$HERE/logs/${RUNG}_mut${RATE}_${SLURM_JOB_ID}.log"
echo "rung $RUNG rate $RATE on $SLURM_NNODES node(s); log $LOG"
srun --ntasks-per-node=1 --gpus-per-node="${GPUS_PER_NODE:-4}" --cpus-per-task="${CPUS_PER_TASK:-128}" --unbuffered \
  bash -c 'exec "$@" --shard "$SLURM_NODEID" --num_shards "$SLURM_NNODES"' _ \
  uv run --no-sync --project "$ROOT" python "$HERE/subset_scan.py" "${ARGS[@]}" 2>&1 | tee "$LOG"
