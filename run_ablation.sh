#!/bin/bash
# ablation: same binning, but codes keep their order (no shuffle). usage: bash run_ablation.sh [steps] [budget_s]
cd "$(dirname "$0")"; export PYTHONPATH=src NT=2
python src/train_nano.py --variant binonly --steps ${1:-1500} --budget ${2:-1150}
