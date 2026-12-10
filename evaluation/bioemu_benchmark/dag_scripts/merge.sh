#!/bin/sh
# CPU job: merge every shard and compare each design with its native ensemble
# (analyze.py, stage compare). Input: shard_*.tar.gz. Output: analysis.tar.gz.
#   merge.sh [analysis settings passed through to analyze.py]
set -eu
REQUIREMENTS=analysis_requirements.txt MODULES="mdtraj numpy"
. ./cpu_env.sh

shards=""
for t in shard_*.tar.gz; do
    d="shards/${t%.tar.gz}"
    mkdir -p "$d"
    tar -xzf "$t" -C "$d"
    shards="$shards $d/out"
done

# shellcheck disable=SC2086  # $shards is a list of paths without spaces
python3 analyze.py --stage compare --shards $shards --out analysis \
    --model-map model_sources.csv "$@"

# vector_path inside the cache points into this sandbox; the CSVs are what
# matters downstream, and the notebook only reads those.
tar -czf analysis.tar.gz analysis
