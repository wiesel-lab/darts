#!/usr/bin/env bash
# Recomputes every experiment from the shipped checkpoints (about 30 minutes on a CPU) and draws
# every figure and table from the new outputs. Needs the data, see data/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."

for k in 1 2 3; do python experiments/experiment$k.py; done
python experiments/experiment4.py --results outputs/experiment3
python experiments/table2.py  --results outputs/experiment1
python experiments/figure1.py --results outputs/experiment1
python experiments/figure2.py --results outputs/experiment2
python experiments/figure3.py --results outputs/experiment3
python experiments/figure4.py --results outputs/experiment4
python experiments/table3.py  --results outputs/experiment4
