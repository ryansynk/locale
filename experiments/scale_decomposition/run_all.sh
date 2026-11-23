#!/usr/bin/env bash
# Every rung x rate in sequence inside the current GPU allocation, skipping
# (rung, rate) pairs whose results file already exists, so it resumes.
#
#   ./run_all.sh                       # default order, all three rates
#   RUNGS="p541 n541" ./run_all.sh     # a subset
#   RATES="0.10" ./run_all.sh
#
# Order: cheap rungs first (p50 at the remaining rates, p541, n541), then
# p1500, p2643, n4571. Wall time on 4 nodes: ~3-6 h for everything;
# n4571 alone is ~1/2 of it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
read -r -a RUNG_LIST <<<"${RUNGS:-p50 p541 n541 p1500 p2643 n4571}"
read -r -a RATE_LIST <<<"${RATES:-0.00 0.05 0.10}"
K="${TOP_K:-1000}"
for rung in "${RUNG_LIST[@]}"; do
  for rate in "${RATE_LIST[@]}"; do
    out="$HERE/results/$rung/locale@8vqiabk9/exact-subset/top$K/$(printf 'mut%.2f.parquet' "$rate")"
    if [ -f "$out" ]; then echo "== $rung $rate: done, skipping"; continue; fi
    echo "== $rung $rate: $(date)"
    "$HERE/run_rung.sh" "$rung" "$rate"
  done
done
echo "all done: $(date)"
