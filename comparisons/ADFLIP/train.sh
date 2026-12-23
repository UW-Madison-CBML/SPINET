#!/bin/bash
set -euo pipefail

echo ">>> host:   $(hostname)"
echo ">>> gpu:    $(nvidia-smi -L 2>/dev/null || echo 'no GPU visible')"
python -c "import torch; print('>>> torch:', torch.__version__, 'cuda available:', torch.cuda.is_available())"

if [[ -f api_keys.txt ]]; then
    export HF_TOKEN=$(head -n 1 api_keys.txt)
    tail -n 1 api_keys.txt > wandb_api.txt
fi

if [[ ! -d ADFLIP ]]; then
    if [[ -f ADFLIP.tar.gz ]]; then
        echo ">>> extracting ADFLIP.tar.gz"
        tar -xzf ADFLIP.tar.gz
    else
        echo ">>> no ADFLIP/ checkout and no ADFLIP.tar.gz to extract" >&2
        exit 1
    fi
fi

export PYTHONPATH="$PWD/ADFLIP:${PYTHONPATH:-}"

echo ">>> running: python train.py $*"
exec python train.py "$@"
