#!/bin/sh
# Front end for the BioEmu benchmark, so each step is one command.
#
#   ./bench.sh prepare mymodel path/to/mymodel_selected.csv
#                                build an HTCondor run for one model
#   ./bench.sh analyze           metrics for every archive under comparisons/
#   ./bench.sh notebook          open benchmark.ipynb
#
# prepare uses the cohort and sampling settings of the published runs
# (--top50 --chunk-size 1 --samples 500); extra flags override them:
#
#   ./bench.sh prepare mymodel in.csv --samples 100 --container-image osdf:///...
#   ./bench.sh analyze --out analysis_v2 --allow-unmapped-runs
#
# run.sh in this directory is a different thing: the HTCondor job executable,
# copied into each run directory by prepare.py. Do not call it yourself.
#
# Set PYTHON to pick an interpreter.
set -eu

cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"

usage() {
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

[ $# -eq 0 ] && usage 1
COMMAND="$1"
shift

case "$COMMAND" in
    -h|--help)
        usage 0
        ;;

    prepare)
        if [ $# -lt 2 ]; then
            echo "usage: ./bench.sh prepare MODEL SELECTED_CSV [extra...]" >&2
            exit 1
        fi
        MODEL="$1"
        INPUT="$2"
        shift 2
        exec "$PYTHON" prepare.py \
            --input "$INPUT" \
            --model "$MODEL" \
            --name "${MODEL}_top50_500" \
            --top50 --chunk-size 1 --samples 500 \
            "$@"
        ;;

    analyze)
        # --out doubles as the cache, so re-running after adding a model only
        # computes the new one.
        exec "$PYTHON" analyze.py \
            --archive-dir comparisons \
            --out analysis \
            --cutoff 0.8 --sequence-separation 4 --pair-rmsd-n 500 \
            "$@"
        ;;

    notebook)
        exec "$PYTHON" -m jupyter lab benchmark.ipynb "$@"
        ;;

    *)
        echo "unknown command: $COMMAND" >&2
        usage 1
        ;;
esac
