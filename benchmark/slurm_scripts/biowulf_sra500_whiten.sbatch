#!/bin/bash
#SBATCH --partition=quick
#SBATCH --gres=gpu:h200:8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=768g
#SBATCH --time=4:00:00
#SBATCH --job-name=whiten
#SBATCH --output=/data/synkrp/locale/slurm_logs/sra500_whiten_%j.out
#SBATCH --error=/data/synkrp/locale/slurm_logs/sra500_whiten_%j.err

# PCA whitening sweep over a finished sra500v2 encoder index
# (configs/sra500/<BASE>_whiten_a<alpha>_d<dim>.yaml) on one 8x H200 node. Per
# alpha and dimension:
# fit the whitening on a 100k-row sample, write the whitened copy of the index
# on all GPUs (skipped when it is already .done), then the exact top-100 scan
# over it at every mutation rate. Nothing is re-embedded: the encoder index of
# <BASE>.yaml must already be built and .done. Each run adds an fp32 copy of
# the index at its dimension (124 GiB at 256-d, 68 GiB at 140-d for the
# default BASE). The results tables at the end include the unwhitened exact
# run.
#
# Resumable: a finished whitened index is not rebuilt and a rate whose results
# file exists is not searched again (FORCE=1 searches again). One run
# failing does not stop the others; the job exits non-zero if any did.
#
#   sbatch slurm_scripts/biowulf_sra500_whiten.sbatch
#   bash slurm_scripts/biowulf_sra500_whiten.sbatch        # on an interactive 8x H200 node
#   ALPHAS="0.50" DIMS="140" RATES="0.0" sbatch slurm_scripts/biowulf_sra500_whiten.sbatch
#
# Knobs (env): ALPHAS ("0.00 0.25 0.50"), DIMS ("140 256"), RATES ("0.0 0.05 0.1"), FORCE (0),
# BASE (biowulf_locale_l6e9itq9_w128_minlen150_sra500v2; the config name
# without _whiten_a<alpha>_d<dim>.yaml).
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

BASE=${BASE:-biowulf_locale_l6e9itq9_w128_minlen150_sra500v2}
read -r -a ALPHA_LIST <<<"${ALPHAS:-0.00 0.25 0.50}"
read -r -a DIM_LIST <<<"${DIMS:-140 256}"
read -r -a RATE_LIST <<<"${RATES:-0.0 0.05 0.1}"
FORCE=${FORCE:-0}
config_for() { echo "configs/sra500/${BASE}_whiten_a${1%%:*}_d${1##*:}.yaml"; }
RUNS=()
for d in "${DIM_LIST[@]}"; do for a in "${ALPHA_LIST[@]}"; do RUNS+=("$a:$d"); done; done

for a in "${RUNS[@]}"; do
    [ -f "$(config_for "$a")" ] || { echo "no config $(config_for "$a")" >&2; exit 1; }
done
echo "alphas: ${ALPHA_LIST[*]}  dims: ${DIM_LIST[*]}  rates: ${RATE_LIST[*]}  node: $(hostname)  gpus: $(nvidia-smi -L | wc -l)  cpus: $(nproc)"

# Paths come from the configs; the encoder index must be finished.
paths() {
    uv run --no-sync python - "$1" <<'PY'
import sys
from jsonargparse import CLI
from src.config import ExperimentConfig
cfg = CLI(ExperimentConfig, as_positional=False, args=["--config", sys.argv[1]])
print(cfg.dataset_dir, cfg.results_dir, cfg.model.index_path(cfg.index_dir),
      cfg.model.results_path(cfg.results_dir))
PY
}
read -r BUNDLE RESULTS INDEX _ <<<"$(paths "$(config_for "${RUNS[0]}")")"
[ -n "${INDEX:-}" ] || { echo "could not read paths from the config" >&2; exit 1; }
if [ ! -f "$INDEX/.done" ]; then
    echo "Encoder index $INDEX is not .done; build it first:" >&2
    echo "  CONFIG=configs/sra500/${BASE}.yaml sbatch slurm_scripts/biowulf_sra500.sbatch" >&2
    exit 1
fi
echo "encoder index: $INDEX"

failed=()
for a in "${RUNS[@]}"; do
    config=$(config_for "$a")
    read -r _ _ _ out_dir <<<"$(paths "$config")"
    ok=1
    for rate in "${RATE_LIST[@]}"; do
        result="$out_dir/$(printf 'mut%.2f.parquet' "$rate")"
        if [ "$FORCE" != 1 ] && [ -f "$result" ]; then
            echo "=== alpha:dim $a @ mutation_rate $rate: $result exists, skipping"
            continue
        fi
        echo "=== alpha:dim $a @ mutation_rate $rate  ($(date)) ==="
        # The first rate builds the whitened index; later rates find it .done.
        if ! uv run --no-sync python scripts/run_benchmark.py \
            --config "$config" --mutation_rate "$rate" --num_shards 1; then
            echo "[FAIL] alpha:dim $a @ mutation_rate $rate" >&2
            ok=0
            break
        fi
    done
    [ "$ok" = 1 ] || failed+=("$a")
done

echo
echo "=== sra500v2 results  ($(date)) ==="
uv run --no-sync python scripts/print_results.py "$RESULTS" "$BUNDLE/queries_mut0.00.parquet" "$BUNDLE/accs.txt" || true

if ((${#failed[@]})); then
    echo "FAILED alpha:dim runs: ${failed[*]}" >&2
    exit 1
fi
echo "Whitening sweep finished: ${RUNS[*]}"
