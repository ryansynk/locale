#!/bin/bash
#SBATCH --partition=quick
#SBATCH --gres=gpu:h200:8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=768g
#SBATCH --time=4:00:00
#SBATCH --job-name=lcp-epsnet
#SBATCH --output=/data/synkrp/locale/slurm_logs/sra500_lcp_epsnet_%j.out
#SBATCH --error=/data/synkrp/locale/slurm_logs/sra500_lcp_epsnet_%j.err

# Epsilon-net study over the LCP-chunked l6e9itq9 sra500v2 index
# (configs/sra500/biowulf_locale_l6e9itq9_lcp5_whole_sra500v2_epsnet_e*.yaml)
# on one 8x H200 node. Per epsilon: build the net (one greedy net per
# accession, one thread per GPU; skipped when the net is already .done), then
# the exact top-100 scan over its centers at every mutation rate. Nothing is
# re-embedded: the encoder index
#   indexes/sra500/locale@l6e9itq9-proj-lcp5-whole-endwin30-minlen150
# must already be built and .done (biowulf_sra500.sbatch with the lcp5_whole
# config). At the end: each net's size against the full index, and the
# results tables with the full-index exact run alongside.
#
# Resumable: a finished net is not rebuilt and a rate whose results file
# exists is not searched again (FORCE=1 searches again), so a job that hits
# its time limit can simply be resubmitted. One epsilon failing does not stop
# the others; the job exits non-zero if any did.
#
#   sbatch slurm_scripts/biowulf_sra500_lcp_epsnet.sbatch            # quick, 4 h
#   sbatch -p gpuh200 --time=12:00:00 slurm_scripts/biowulf_sra500_lcp_epsnet.sbatch
#   bash slurm_scripts/biowulf_sra500_lcp_epsnet.sbatch              # on an interactive 8x H200 node
#   EPSILONS="0.30 0.40" RATES="0.0" sbatch slurm_scripts/biowulf_sra500_lcp_epsnet.sbatch
#
# Knobs (env): EPSILONS ("0.20 0.25 0.30 0.40"), RATES ("0.0 0.05 0.1"),
# MODE (whole; the lcp_short_contig mode in the config names), FORCE (0).
# Logs: /data/synkrp/locale/slurm_logs/sra500_lcp_epsnet_<jobid>.{out,err}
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
read -r -a EPS_LIST <<<"${EPSILONS:-0.20 0.25 0.30 0.40}"
read -r -a RATE_LIST <<<"${RATES:-0.0 0.05 0.1}"
FORCE=${FORCE:-0}
config_for() { echo "configs/sra500/biowulf_locale_l6e9itq9_lcp5_${MODE}_sra500v2_epsnet_e$1.yaml"; }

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

failed=()
for e in "${EPS_LIST[@]}"; do
    config=$(config_for "$e")
    out_dir="$RESULTS/$(basename "$INDEX")/epsnet-e$e/top100"
    ok=1
    for rate in "${RATE_LIST[@]}"; do
        result="$out_dir/$(printf 'mut%.2f.parquet' "$rate")"
        if [ "$FORCE" != 1 ] && [ -f "$result" ]; then
            echo "=== epsilon $e @ mutation_rate $rate: $result exists, skipping"
            continue
        fi
        echo "=== epsilon $e @ mutation_rate $rate  ($(date)) ==="
        # The first rate builds the net; later rates find it .done.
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
uv run --no-sync python - "$INDEX" "${EPS_LIST[@]}" <<'PY' || true
import sys
from pathlib import Path
import numpy as np

index = Path(sys.argv[1])
def rows(p):
    return int(np.fromfile(p, dtype=np.uint32, count=1)[0])
full = rows(index / "embeddings.fbin")
print(f"{'index':<14}{'vectors':>14}{'kept':>9}{'compression':>13}{'GB':>8}")
print(f"{'full (exact)':<14}{full:>14,}{'100.0%':>9}{'1.00x':>13}{(index / 'embeddings.fbin').stat().st_size / 2**30:>8.1f}")
for e in sys.argv[2:]:
    d = index / f"epsnet-e{e}"
    f = d / "embeddings.fbin"
    if not (d / ".done").exists() or not f.exists():
        print(f"{'epsnet-e' + e:<14}{'not built':>14}")
        continue
    n = rows(f)
    print(f"{'epsnet-e' + e:<14}{n:>14,}{n / full:>9.1%}{full / n:>12.2f}x{f.stat().st_size / 2**30:>8.1f}")
PY

echo
echo "=== sra500v2 results  ($(date)) ==="
uv run --no-sync python scripts/print_results.py "$RESULTS" "$BUNDLE/queries_mut0.00.parquet" "$BUNDLE/accs.txt" || true

if ((${#failed[@]})); then
    echo "FAILED epsilons: ${failed[*]}" >&2
    exit 1
fi
echo "Epsilon-net study finished: ${EPS_LIST[*]}"
