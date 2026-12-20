#!/bin/sh
# DAGMan POST script for one sampling node (one chunk).
#   chunk_post.sh LEDGER CHUNK_ID $RETURN $RETRY $MAX_RETRIES
#
# Records the attempt in the run's ledger, then decides the node's fate:
#   job succeeded               -> exit 0
#   job failed, retries left    -> exit 1, so DAGMan retries the node
#   job failed, no retries left -> exit 0: the failure is tolerated here and
#                                  judged per model by collect.sh, so one bad
#                                  sequence cannot block the analysis of the rest
set -u
ledger="$1" chunk="$2" ret="$3" retry="$4" max="$5"
printf '%s,%s,%s\n' "$chunk" "$retry" "$ret" >> "$ledger"
[ "$ret" -eq 0 ] && exit 0
[ "$retry" -lt "$max" ] && exit 1
echo "chunk $chunk failed after $((retry + 1)) attempts (last return $ret); tolerated" >&2
exit 0
