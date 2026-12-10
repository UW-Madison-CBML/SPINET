#!/bin/sh
# CPU job: per-ensemble metrics for one shard of archives (analyze.py, stage
# ensembles). Input: in/<run_folder>/batch_*.tar.gz. Output: shard_out.tar.gz.
#   analyze_shard.sh [analysis settings passed through to analyze.py]
set -eu
REQUIREMENTS=analysis_requirements.txt MODULES="mdtraj numpy"
. ./cpu_env.sh

finish() {
    status=$?
    trap - EXIT
    tar -czf shard_out.tar.gz out 2>/dev/null || tar -czf shard_out.tar.gz --files-from /dev/null
    exit "$status"
}
trap finish EXIT

python3 analyze.py --stage ensembles --archive-dir in --out out \
    --model-map model_sources.csv "$@"
