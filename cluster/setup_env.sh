#!/bin/bash
# One-time Python environment for the JEV shrinkage study on MIT Engaging (run on a login node):
#   bash cluster/setup_env.sh > ~/orcd/pool/logs/setup_env.log 2>&1 &
# Versions pinned to the Mac environment. From Engaging, PyPI's file server gave about 1.3 MB/s per connection
# (2026-11-21), so pip only RESOLVES the packages here (--dry-run --report), the wheels are then fetched with
# 12 parallel downloads, and pip installs from that local folder. torch 2.15.0 is built for CUDA 13.2; the GPU
# nodes run driver 590.48 (CUDA 13.1 series), which runs CUDA 13.x builds (minor-version compatibility).
set -e
module load miniforge/25.11.0-0
ENV=$HOME/orcd/pool/envs/shrink
W=$HOME/orcd/pool/wheels
[ -d "$ENV" ] || conda create -y -p "$ENV" python=3.11
source activate "$ENV" || conda activate "$ENV"
python -m pip install --upgrade pip -q
PKGS="torch==2.15.0 transformers==5.22.2 datasets==5.2.0 scikit-learn==1.9.1 scipy==1.17.1 numpy==2.4.6 \
pandas==3.1.1 peft==0.22.0 matplotlib==3.11.2 accelerate"
python -m pip install $PKGS --extra-index-url https://download.pytorch.org/whl/cu132 \
    --dry-run --ignore-installed --report "$W.report.json" -q
mkdir -p "$W" && cd "$W"
python -c "
import json; r = json.load(open('$W.report.json'))
print('\n'.join(i['download_info']['url'] for i in r['install']))" > urls.txt
echo "downloading $(wc -l < urls.txt) wheels"
xargs -P 12 -n 1 curl -sSLO --retry 3 < urls.txt
for f in *%2B*; do [ -e "$f" ] && mv "$f" "${f//%2B/+}"; done   # curl keeps "%2B" from the URL; pip needs "+"
python -m pip install --no-index --find-links "$W" $PKGS
python -c "import torch, transformers, datasets, sklearn, peft; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'datasets', datasets.__version__, 'peft', peft.__version__)"
echo SETUP_DONE
