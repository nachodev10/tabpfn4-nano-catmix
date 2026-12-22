#!/bin/bash
# One command: bash run_all.sh   (CPU only; ~2 h on 2 cores, much less on a laptop GPU/MPS)
# Needs: pip install -r requirements.txt ; TABPFN_TOKEN (optional, only for the TabPFN-4 reference row)
set -e; cd "$(dirname "$0")"; export PYTHONPATH=src
mkdir -p data results ckpt
[ -f data/300k_150x5_2.h5 ] || curl -L -o data/300k_150x5_2.h5 "https://ndownloader.figshare.com/files/58932628?private_link=63fc1ada93e42e388e63"
for v in base catmix binonly; do
  python src/train_nano.py --variant $v --steps 1500 --budget 100000   # resumable if interrupted
done
python src/eval_baselines.py                       # logreg + LightGBM
[ -n "$TABPFN_TOKEN" ] && python src/eval_baselines.py --tabpfn v4_default || echo "skipping TabPFN-4 API row"
python src/eval_nano.py
python src/analyze.py
