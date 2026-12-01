#!/bin/sh
# Thin front end for pipeline.py, so a run is one command with one argument.
#
#   ./run.sh adflip                 local stages for adflip, target structures
#   ./run.sh adflip decoy           same, decoy structures
#   ./run.sh adflip target --stage score --workers 8
#
# Anything starting with a pipeline.py subcommand is forwarded unchanged:
#
#   ./run.sh plan --method adflip --kind decoy
#   ./run.sh verify
#   ./run.sh status
#   ./run.sh assets --temperature 320
#   ./run.sh summarize --common-domains --out summarized
#
# Set PYTHON to pick an interpreter, DYNAMICMPNN_SRC to point at the
# DynamicMPNN checkout's src/ if it is not a sibling of this repository.
set -eu

cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

[ $# -eq 0 ] && usage 1
case "$1" in
    -h|--help) usage 0 ;;
esac

case "$1" in
    plan|run|verify|status|assets|summarize)
        exec "$PYTHON" pipeline.py "$@"
        ;;
esac

METHOD="$1"
shift

KIND=target
if [ $# -gt 0 ]; then
    case "$1" in
        target|decoy) KIND="$1"; shift ;;
    esac
fi

exec "$PYTHON" pipeline.py run --method "$METHOD" --kind "$KIND" "$@"
