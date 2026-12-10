#!/bin/sh
# Test BioEmu benchmark
set -eu

cd "$(dirname "$0")"
HERE="$PWD"
PYTHON="${PYTHON:-python3}"
IMAGE="pelican://chtc.wisc.edu/researchdrive/dbhaskar3/CHTC/sheaf_protein_dynamics/bioemu1_haiku015.sif"
RUNS="native_test testmodel"

model_of() { echo "${1%_test}"; }

case "${1:-}" in
    sample)
        for run in $RUNS; do
            "$PYTHON" ../prepare.py \
                --input "$HERE/test.csv" \
                --model "$(model_of "$run")" \
                --name "$run" \
                --out-root "$HERE/runs" \
                --top50 --chunk-size 1 --samples 20 \
                --container-image "$IMAGE"
            (cd "runs/$run" && condor_submit sample.sub)
        done
        echo "Watch with: condor_q   (then: ./test/test.sh analyze)"
        ;;

    analyze)
        for run in $RUNS; do
            set -- "runs/$run"/outputs/batch_*.tar.gz
            if [ ! -e "$1" ]; then
                echo "No archive yet in runs/$run/outputs; check runs/$run/logs/*.err" >&2
                exit 1
            fi
            mkdir -p "comparisons/$run"
            cp "$@" "comparisons/$run/"
        done
        mkdir -p logs
        condor_submit analyze.sub
        echo "Watch with: condor_q   (then: ./test/test.sh check)"
        ;;

    check)
        [ -e analysis.tar.gz ] || { echo "analysis.tar.gz not back yet; see logs/" >&2; exit 1; }
        rm -rf analysis && tar -xzf analysis.tar.gz
        for run in $RUNS; do
            echo "=== $run: job status ==="
            for a in "runs/$run"/outputs/batch_*.tar.gz; do
                tar -xzOf "$a" --wildcards '*/status.txt' 2>/dev/null || echo "no status.txt in $a"
            done
        done
        for f in label_audit ensemble_summary candidate_vs_native failures; do
            echo "=== analysis/$f.csv ==="
            cat "analysis/$f.csv" 2>/dev/null || echo "(missing)"
        done
        ;;

    clean)
        rm -rf runs comparisons analysis analysis.tar.gz logs
        ;;

    *)
        sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
        exit 1
        ;;
esac
