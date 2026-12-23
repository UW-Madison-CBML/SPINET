#!/bin/sh
# CPU job: execute benchmark.ipynb headless against the merged analysis.
# Settings arrive as BENCH_* environment variables (see the notebook's config
# cell). Output: report.tar.gz with multimodel_results/ and the executed
# notebook as .ipynb and .html.
set -eu
REQUIREMENTS=report_requirements.txt MODULES="pandas seaborn matplotlib nbconvert ipykernel"
. ./cpu_env.sh

finish() {
    status=$?
    trap - EXIT
    set --
    for f in multimodel_results benchmark_executed.ipynb benchmark_executed.html; do
        [ -e "$f" ] && set -- "$@" "$f"
    done
    tar -czf report.tar.gz --files-from /dev/null "$@"
    exit "$status"
}
trap finish EXIT

tar -xzf analysis.tar.gz
export BENCH_MODULE_DIR="$PWD"
export BENCH_DATA_DIR="$PWD/analysis"
export BENCH_OUTPUT_DIR="$PWD/multimodel_results"
export BENCH_MODEL_SOURCES="$PWD/model_sources.csv"

python3 -m nbconvert --to notebook --execute benchmark.ipynb \
    --output benchmark_executed.ipynb --ExecutePreprocessor.timeout=7200
python3 -m nbconvert --to html benchmark_executed.ipynb --output benchmark_executed.html
