#!/bin/sh
# Run the BioEmu benchmark as one HTCondor DAG, for any number of models.
#
#   ./bioemu_dag.sh run    CONFIG NAME [dag_prep flags]   build dags/NAME and submit it
#   ./bioemu_dag.sh prep   CONFIG NAME [dag_prep flags]   build only, to inspect first
#   ./bioemu_dag.sh submit NAME                           submit a built DAG; after a
#                                                         failure, resumes from its rescue DAG
#   ./bioemu_dag.sh status NAME                           progress and per-model verdicts
#
# CONFIG is a model CSV (model,label,selected_csv,reuse_run); see dag_prep.py -h
# for the format and every flag. Results end up in dags/NAME/analysis/ and
# dags/NAME/report/. Set PYTHON to pick an interpreter.
#
# Generated using Claude Opus 5.5
set -eu

cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
ROOT="$PWD/dags"

usage() {
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

workspace() {
    ws="$ROOT/$1"
    [ -f "$ws/bioemu.dag" ] || { echo "no DAG at $ws/bioemu.dag" >&2; exit 1; }
}

submit() {
    workspace "$1"
    max_idle=$("$PYTHON" -c "import json,sys; a=json.load(open(sys.argv[1]))['argv']; print(a[a.index('--max-idle')+1] if '--max-idle' in a else 300)" "$ws/dag_prep.json")
    # From inside the workspace so DAGMan's own files (.dagman.out, rescue DAGs)
    # sit beside the DAG. A rescue DAG, if present, is picked up automatically.
    cd "$ws"
    condor_submit_dag -maxidle "$max_idle" bioemu.dag
    echo "Watch with: ./bioemu_dag.sh status $1"
}

[ $# -eq 0 ] && usage 1
command="$1"
shift

case "$command" in
    -h|--help)
        usage 0
        ;;
    prep|run)
        [ $# -ge 2 ] || usage 1
        config="$1" name="$2"
        shift 2
        "$PYTHON" dag_prep.py --config "$config" --name "$name" --dag-root "$ROOT" "$@"
        [ "$command" = run ] && submit "$name"
        ;;
    submit)
        [ $# -eq 1 ] || usage 1
        submit "$1"
        ;;
    status)
        [ $# -eq 1 ] || usage 1
        workspace "$1"
        echo "=== DAG ==="
        if [ -f "$ws/bioemu.dag.dagman.out" ]; then
            grep -E 'Done +Pre +Queued' -A 2 "$ws/bioemu.dag.dagman.out" | tail -3
            grep -E 'EXITING WITH STATUS' "$ws/bioemu.dag.dagman.out" | tail -1 || true
        else
            echo "not submitted yet"
        fi
        echo "=== sampling attempts that failed ==="
        cat "$ws"/ledger/*.csv 2>/dev/null | awk -F, '$3 != 0' | head -20
        for f in "$ws"/collect/*.txt; do
            [ -e "$f" ] || continue
            echo "=== $(basename "$f" .txt) ==="
            grep -E 'chunks|verdict' "$f"
        done
        [ -f "$ws/analysis/model_summary.csv" ] && echo "=== analysis: $ws/analysis/model_summary.csv ==="
        [ -d "$ws/report/multimodel_results" ] && echo "=== report: $ws/report/ ==="
        true
        ;;
    *)
        echo "unknown command: $command" >&2
        usage 1
        ;;
esac
