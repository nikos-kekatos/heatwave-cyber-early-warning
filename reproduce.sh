#!/usr/bin/env bash
# Reproduce every number and figure of the paper.
#   ./reproduce.sh          analysis from the committed per-day results (a few minutes)
#   ./reproduce.sh --full   also re-simulates all 3,600 days into results/raw_rerun and compares them with
#                           results/raw (about 70 minutes on 4 cores)
# The check at the end fails if any committed result file changes. Per-scan timings (results/timing.json)
# depend on the machine and are not checked.
set -euo pipefail
cd "$(dirname "$0")"
JOBS="${JOBS:-4}"
cd code
python3 test_grid.py
if [ "${1:-}" = "--full" ]; then
  RAW_DIR=../results/raw_rerun python3 run_sims.py --jobs "$JOBS"
  python3 compare_raw.py ../results/raw ../results/raw_rerun
fi
python3 analyse.py
python3 facts.py
python3 paired_lead.py
python3 paired_combined.py
python3 extra_review4.py
python3 timing.py
cd ../figures
python3 fig_results.py
python3 tikz_d.py
cd ..
if command -v git >/dev/null && git rev-parse --git-dir >/dev/null 2>&1; then
  if git diff --quiet -- results ':!results/timing.json' figures/*.tex; then
    echo "OK: all result files and figure sources match the committed versions."
  else
    echo "MISMATCH:"; git diff --stat -- results ':!results/timing.json' figures/*.tex; exit 1
  fi
fi
