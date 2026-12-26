#!/bin/bash
# Submit the whole deduplicated sra4571 pipeline on Biowulf as dependency-
# chained jobs (the dedup counterpart of biowulf_sra4571.sh):
#   dedup   1 CPU job on norm: hash + count every chunk (biowulf_sra4571_dedup.sbatch)
#   embed   32-task job array, one 8x H200 node per shard on quick, afterok dedup
#   merge   1 CPU job on norm, afterok the embed array
#   search  one 4-task 4x A100 array per rate on quick or gpu, afterok merge
# Run from a login node:
#   bash slurm_scripts/biowulf_sra4571_dedup.sh              # everything
#   FROM=embed  bash slurm_scripts/biowulf_sra4571_dedup.sh  # dedup.npz already written
#   FROM=merge  bash slurm_scripts/biowulf_sra4571_dedup.sh  # shards already .done
#   FROM=search bash slurm_scripts/biowulf_sra4571_dedup.sh  # index already merged
# Knobs (env):
#   CONFIG        encoder config (the dedup LCP config below)
#   EMBED_SHARDS  32; the dedup job and every embed resubmission must use the
#                 same count
#   EMBED_ARRAY   which shards to submit, default 0-(EMBED_SHARDS-1); set it to
#                 the missing ids (e.g. "0,7") with FROM=embed after a failure
#   EMBED_GPU     h200 (quick, 8 GPUs per shard) or a100 (gpu, 4 GPUs per shard,
#                 the embed sbatch's own defaults) if the H200 queue is slow
#   SEARCH_SHARDS 4
#   RATES         "0.00 0.05 0.10"
# Logs: /data/synkrp/locale/slurm_logs/sra4571_<step>_*.out
#
# A downstream job is cancelled (DependencyNeverSatisfied) if its upstream
# fails or times out. Every step is resumable: fix, then rerun this script
# with FROM= and, for the embed, EMBED_ARRAY= set to what is left.
set -euo pipefail
cd /home/synkrp/locale/benchmark
export PATH="$HOME/.local/bin:$PATH"

# Batch jobs inherit this shell's soft process limit (1024), which 8 embed
# ranks on a 96-CPU node exceed.
ulimit -u "$(ulimit -Hu)"

export CONFIG=${CONFIG:-configs/sra4571/biowulf_locale_l64hnt015_lcp5_whole_sra4571_dedup_qwhole.yaml}
EMBED_SHARDS=${EMBED_SHARDS:-32}
EMBED_ARRAY=${EMBED_ARRAY:-0-$((EMBED_SHARDS - 1))}
EMBED_GPU=${EMBED_GPU:-h200}
SEARCH_SHARDS=${SEARCH_SHARDS:-4}
RATES=${RATES:-"0.00 0.05 0.10"}
FROM=${FROM:-dedup}
[ -f "$CONFIG" ] || { echo "no such config: $CONFIG"; exit 1; }
mkdir -p /data/synkrp/locale/slurm_logs

case "$EMBED_GPU" in
  h200) embed_flags=(--partition=quick --gres=gpu:h200:8 --cpus-per-task=96 --mem=400g --time=2:00:00) ;;
  a100) embed_flags=() ;;
  *) echo "EMBED_GPU must be h200 or a100 (got '$EMBED_GPU')"; exit 1 ;;
esac
echo "config: $CONFIG"
echo "embed: shards $EMBED_ARRAY of $EMBED_SHARDS on $EMBED_GPU  search shards: $SEARCH_SHARDS  rates: $RATES  from: $FROM"

dep=""
case "$FROM" in
  dedup)
    dedup=$(NUM_SHARDS=$EMBED_SHARDS sbatch --parsable slurm_scripts/biowulf_sra4571_dedup.sbatch)
    echo "dedup:  $dedup"
    dep="--dependency=afterok:$dedup"
    ;&
  embed)
    embed=$(NUM_SHARDS=$EMBED_SHARDS sbatch --parsable $dep "${embed_flags[@]}" \
      --array="$EMBED_ARRAY" slurm_scripts/biowulf_sra4571_embed.sbatch)
    echo "embed:  $embed  (array $EMBED_ARRAY) ${dep:+(after dedup)}"
    dep="--dependency=afterok:$embed"
    ;&
  merge)
    merge=$(sbatch --parsable $dep slurm_scripts/biowulf_sra4571_merge.sbatch "$EMBED_SHARDS")
    echo "merge:  $merge  ${dep:+(after embed)}"
    dep="--dependency=afterok:$merge"
    ;&
  search)
    for rate in $RATES; do
      s=$(NUM_SHARDS=$SEARCH_SHARDS sbatch --parsable $dep --partition=quick,gpu \
        --array="0-$((SEARCH_SHARDS - 1))" \
        slurm_scripts/biowulf_sra4571_search.sbatch "$rate" "$CONFIG")
      echo "search: $s  mut$rate (array 0-$((SEARCH_SHARDS - 1))) ${dep:+(after merge)}"
    done
    ;;
  *) echo "FROM must be dedup, embed, merge or search (got '$FROM')"; exit 1 ;;
esac
echo "watch:  squeue -u $USER -o '%.12i %.22j %.9P %.8T %.10M %R'"
echo "count:  grep '^Dedup:' /data/synkrp/locale/slurm_logs/sra4571_dedup_*.out"
