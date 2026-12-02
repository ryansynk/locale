#!/bin/bash
#SBATCH --partition=gpuh200
#SBATCH --gres=gpu:h200:8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=768g
#SBATCH --time=24:00:00
#SBATCH --job-name=lcp-mergednet
#SBATCH --output=/data/synkrp/locale/slurm_logs/sra500_lcp_mergednet_%j.out
#SBATCH --error=/data/synkrp/locale/slurm_logs/sra500_lcp_mergednet_%j.err

# Merged epsilon-net study over the LCP-chunked l6e9itq9 sra500v2 index
# (configs/sra500/biowulf_locale_l6e9itq9_lcp5_whole_sra500v2_mergednet_l0.20_e*.yaml)
# on one 8x H200 node: the cross-accession net. Level 1 is every accession's
# own epsilon net at 0.20 (the sibling epsnet-e0.20 index; built here first,
# without searching, if it is not .done). Per merge epsilon: one greedy net
# over all level-1 centers, then the exact top-100 scan over the merged
# centers at every mutation rate. Epsilons run largest first: fewest centers,
# so fastest and least GPU memory.
#
# Cost, from the code and the level-1 size (not yet measured on this index):
#   - level 1 is 111,570,170 x 256 fp32 = 114 GB, read into host memory.
#   - the merge compares every row with every center so far, so its time
#     grows with rows x centers. The centers are split evenly over the node's
#     GPUs and each scores every batch against its share, so 8 GPUs should take
#     about an eighth of one GPU's time (not yet measured). One GPU reached 41.5 M rows and
#     19.7 M centers of the 0.40 merge in 1 h 35 min; the small epsilons keep
#     the most centers and are the slowest.
#   - each GPU holds only its share of the centers: at most 111.6 M / 8 rows
#     (14 GB) on 8 GPUs, so no merge can run out of GPU memory there. On a
#     single GPU a merge that keeps more than 67.1 M centers still does (the
#     buffer doubles to 114 GB while the old 69 GB one is held).
#
# Resumable per epsilon: a finished merged net is not rebuilt and a rate
# whose results file exists is not searched again (FORCE=1 searches again).
# A merge that is killed part-way starts over. One epsilon failing does not
# stop the others; the job exits non-zero if any did.
#
#   sbatch slurm_scripts/biowulf_sra500_lcp_mergednet.sbatch          # gpuh200, 24 h
#   EPSILONS="0.40 0.30" sbatch -p quick --time=4:00:00 slurm_scripts/biowulf_sra500_lcp_mergednet.sbatch
#   bash slurm_scripts/biowulf_sra500_lcp_mergednet.sbatch            # on an interactive 8x H200 node
#
# Knobs (env): EPSILONS ("0.40 0.30 0.20 0.15 0.10 0.05 0.02"), RATES
# ("0.0 0.05 0.1"), MODE (whole), FORCE (0).
# Logs: /data/synkrp/locale/slurm_logs/sra500_lcp_mergednet_<jobid>.{out,err}
set -uo pipefail

# Batch jobs inherit the login shell's soft `ulimit -u` 1024 and threads
# count against it (see biowulf_sra500.sbatch).
ulimit -u "$(ulimit -Hu)"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/data/$USER/.cache/uv
export UV_PYTHON_INSTALL_DIR=/data/$USER/uv/python
export UV_TOOL_DIR=/data/$USER/uv/tools
export UV_PROJECT_ENVIRONMENT=/data/$USER/venvs/locale
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /home/synkrp/locale/benchmark || exit 1

MODE=${MODE:-whole}
LEVEL1=0.20  # per_accession_epsilon of the configs
read -r -a EPS_LIST <<<"${EPSILONS:-0.40 0.30 0.20 0.15 0.10 0.05 0.02}"
read -r -a RATE_LIST <<<"${RATES:-0.0 0.05 0.1}"
FORCE=${FORCE:-0}
config_for() { echo "configs/sra500/biowulf_locale_l6e9itq9_lcp5_${MODE}_sra500v2_mergednet_l${LEVEL1}_e$1.yaml"; }

for e in "${EPS_LIST[@]}"; do
    [ -f "$(config_for "$e")" ] || { echo "no config $(config_for "$e")" >&2; exit 1; }
done
echo "epsilons: ${EPS_LIST[*]}  rates: ${RATE_LIST[*]}  node: $(hostname)  gpus: $(nvidia-smi -L | wc -l)  cpus: $(nproc)"

# Paths come from the first config; the encoder index must be finished.
read -r BUNDLE RESULTS INDEX <<<"$(uv run --no-sync python - "$(config_for "${EPS_LIST[0]}")" <<'PY'
import sys
from jsonargparse import CLI
from src.config import ExperimentConfig
cfg = CLI(ExperimentConfig, as_positional=False, args=["--config", sys.argv[1]])
print(cfg.dataset_dir, cfg.results_dir, cfg.model.index_path(cfg.index_dir))
PY
)"
[ -n "${INDEX:-}" ] || { echo "could not read paths from the config" >&2; exit 1; }
if [ ! -f "$INDEX/.done" ]; then
    echo "Encoder index $INDEX is not .done; build it first:" >&2
    echo "  CONFIG=configs/sra500/biowulf_locale_l6e9itq9_lcp5_${MODE}_sra500v2.yaml sbatch slurm_scripts/biowulf_sra500.sbatch" >&2
    exit 1
fi
echo "encoder index: $INDEX"

# Level 1 once, up front: without a finished sibling net every merged config
# would build a private copy of it under its own directory.
L1_CONFIG="configs/sra500/biowulf_locale_l6e9itq9_lcp5_${MODE}_sra500v2_epsnet_e${LEVEL1}.yaml"
if [ -f "$INDEX/epsnet-e$LEVEL1/.done" ]; then
    echo "level 1: $INDEX/epsnet-e$LEVEL1 (.done)"
else
    echo "=== level 1: building epsnet-e$LEVEL1 from $L1_CONFIG  ($(date)) ==="
    uv run --no-sync python scripts/run_benchmark.py \
        --config "$L1_CONFIG" --num_shards 1 --no_search true ||
        { echo "level-1 net build failed" >&2; exit 1; }
fi

failed=()
for e in "${EPS_LIST[@]}"; do
    config=$(config_for "$e")
    out_dir="$RESULTS/$(basename "$INDEX")/mergednet-l$LEVEL1-e$e/top100"
    ok=1
    for rate in "${RATE_LIST[@]}"; do
        result="$out_dir/$(printf 'mut%.2f.parquet' "$rate")"
        if [ "$FORCE" != 1 ] && [ -f "$result" ]; then
            echo "=== epsilon $e @ mutation_rate $rate: $result exists, skipping"
            continue
        fi
        echo "=== epsilon $e @ mutation_rate $rate  ($(date)) ==="
        # The first rate builds the merged net; later rates find it .done.
        if ! uv run --no-sync python scripts/run_benchmark.py \
            --config "$config" --mutation_rate "$rate" --num_shards 1; then
            echo "[FAIL] epsilon $e @ mutation_rate $rate" >&2
            ok=0
            break
        fi
    done
    [ "$ok" = 1 ] || failed+=("$e")
done

echo
echo "=== net sizes  ($(date)) ==="
uv run --no-sync python - "$INDEX" "$LEVEL1" "${EPS_LIST[@]}" <<'PY' || true
import sys
from pathlib import Path
import numpy as np

index = Path(sys.argv[1])
def rows(p):
    return int(np.fromfile(p, dtype=np.uint32, count=1)[0])
full = rows(index / "embeddings.fbin")
print(f"{'index':<24}{'vectors':>14}{'kept':>9}{'compression':>13}{'GB':>8}")
print(f"{'full (exact)':<24}{full:>14,}{'100.0%':>9}{'1.00x':>13}{(index / 'embeddings.fbin').stat().st_size / 2**30:>8.1f}")
level1 = sys.argv[2]
names = [f"epsnet-e{level1}"] + [f"mergednet-l{level1}-e{e}" for e in sys.argv[3:]]
for name in names:
    d = index / name
    f = d / "embeddings.fbin"
    if not (d / ".done").exists() or not f.exists():
        print(f"{name:<24}{'not built':>14}")
        continue
    n = rows(f)
    print(f"{name:<24}{n:>14,}{n / full:>9.1%}{full / n:>12.2f}x{f.stat().st_size / 2**30:>8.1f}")
PY

echo
echo "=== sra500v2 results  ($(date)) ==="
uv run --no-sync python scripts/print_results.py "$RESULTS" "$BUNDLE/queries_mut0.00.parquet" "$BUNDLE/accs.txt" || true

if ((${#failed[@]})); then
    echo "FAILED epsilons: ${failed[*]}" >&2
    exit 1
fi
echo "Merged epsilon-net study finished: ${EPS_LIST[*]}"
