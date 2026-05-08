#!/usr/bin/env bash
set -euo pipefail

mamba run -n STAGATE-py39 python main.py \
    --input-h5ad  data/mixed/mixed_maped.h5ad \
    --output-h5ad results/mixed_maped_stagate.h5ad \
    --clean-layer source \
    --mae-output-dir results/mixed_maped_stagate_mae \
    --n-epochs 500 \
    --n-top-genes 3000 \
    --hvg-flavor cell_ranger \
    --graph-model KNN \
    --k-cutoff 6 \
    --hidden-dims 512,30 \
    --alpha 0 \
    --save-reconstruction true \
    --save-loss true \
    --save-attention false \
    --random-seed 2020
