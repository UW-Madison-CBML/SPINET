#!/bin/sh
# HTCondor executable: check the GPU, sample one chunk, pack the results.
# Arguments: $1 = chunk CSV name, $2 = samples per sequence.
set -eu

# Keep HuggingFace and Matplotlib inside the job sandbox; the shared home
# directory is not writable on the execute node.
export HOME="$PWD/home"
export HF_HOME="$HOME/.cache/huggingface"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

mkdir -p "$HOME" results

# Pack whatever exists even when sampling fails, so partial results and the
# failure reasons in status.txt come back instead of being discarded.
finish() {
    status=$?
    trap - EXIT
    echo '=== PACK RESULTS ==='
    if tar -czf batch_results.tar.gz results && tar -tzf batch_results.tar.gz >/dev/null; then
        ls -lh batch_results.tar.gz
    else
        echo 'ERROR packing results' >&2
        status=1
    fi
    exit "$status"
}
trap finish EXIT

# Fail fast on a node whose GPU is unusable, before loading model weights.
python3 - <<'PY'
import torch

assert torch.cuda.is_available(), 'No CUDA device visible'
x = torch.arange(10, device='cuda', dtype=torch.float32)
assert (x ** 3).sum().item() == 2025.0, 'GPU arithmetic check failed'
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY

python3 worker.py "$1" "$2"
