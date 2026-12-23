#!/bin/sh
# DAGMan POST script of a model's COLLECT node (a NOOP node: nothing is
# submitted). Runs once every sampling node of the model has finished.
#   collect.sh WORKSPACE RUN_FOLDER KIND MIN_YIELD
# KIND is "sample" (sampled by this DAG; success is read from the ledger) or
# "reuse" (an earlier run's archives; success means the archive exists).
#
# 1. Hard-links every expected archive that exists into its shard's input
#    directory, shards/<shard>/in/<run_folder>/, which the shard job transfers.
# 2. Writes collect/<run_folder>.txt and fails the node if the fraction of
#    successful chunks is below MIN_YIELD. A failed node stops this model's
#    branch and the final merge; the rescue DAG resumes from here.
set -eu
ws="$1" run="$2" kind="$3" min="$4"
cd "$ws"
mkdir -p collect
report="collect/$run.txt"

expected=0 present=0
for list in shards/"$run"__s[0-9][0-9][0-9]/expected.txt; do
    shard_dir=$(dirname "$list")
    mkdir -p "$shard_dir/in/$run"
    while IFS= read -r archive; do
        [ -n "$archive" ] || continue
        expected=$((expected + 1))
        if [ -e "$archive" ]; then
            present=$((present + 1))
            ln -f "$archive" "$shard_dir/in/$run/" 2>/dev/null || cp -f "$archive" "$shard_dir/in/$run/"
        fi
    done < "$list"
done

if [ "$kind" = sample ]; then
    # Last ledger line per chunk is its final attempt.
    succeeded=$(awk -F, '{last[$1]=$3} END {n=0; for (c in last) if (last[c]==0) n++; print n}' "ledger/$run.csv" 2>/dev/null || echo 0)
    failed_chunks=$(awk -F, '{last[$1]=$3} END {for (c in last) if (last[c]!=0) printf "%s ", c}' "ledger/$run.csv" 2>/dev/null || true)
else
    succeeded=$present
    failed_chunks=""
fi

ok=$(awk -v s="$succeeded" -v e="$expected" -v m="$min" 'BEGIN {print (e > 0 && s / e >= m) ? 1 : 0}')
{
    echo "run_folder:      $run"
    echo "kind:            $kind"
    echo "chunks expected: $expected"
    echo "archives found:  $present"
    echo "chunks ok:       $succeeded"
    echo "failed chunks:   ${failed_chunks:-none}"
    echo "min yield:       $min"
    echo "verdict:         $([ "$ok" = 1 ] && echo PASS || echo FAIL)"
} | tee "$report"
[ "$ok" = 1 ]
