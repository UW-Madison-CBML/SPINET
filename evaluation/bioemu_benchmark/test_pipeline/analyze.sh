#!/bin/sh
set -eu
export HOME="$PWD/home"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
mkdir -p "$HOME"

finish() {
    status=$?
    trap - EXIT
    tar -czf analysis.tar.gz analysis 2>/dev/null || tar -czf analysis.tar.gz --files-from /dev/null
    exit "$status"
}
trap finish EXIT

ls -R comparisons
python3 analyze.py \
    --archive-dir comparisons \
    --out analysis \
    --model-map test_sources.csv \
    --cutoff 0.8 --sequence-separation 4 --pair-rmsd-n 500

echo '=== candidate_vs_native.csv ==='
cat analysis/candidate_vs_native.csv
