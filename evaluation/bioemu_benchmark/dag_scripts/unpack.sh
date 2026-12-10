#!/bin/sh
# DAGMan POST script: if the job succeeded, unpack its returned tarball into the
# workspace so the results can be read without extracting anything by hand.
#   unpack.sh $RETURN TARBALL DEST
set -eu
ret="$1" tarball="$2" dest="$3"
[ "$ret" -eq 0 ] || exit "$ret"
mkdir -p "$dest"
tar -xzf "$tarball" -C "$dest"
