#!/bin/bash
# run_eval.sh MODEL_NAME DATA_NAME HIST VIEW [POOLS]
# embeddings with HIST previous transactions of context -> XGBoost downstream (PCA-64)
set -e
M=$1; D=$2; H=$3; V=${4:-mapped}; P=${5:-eot,mean}
python -m tfm2.embed --model runs/models/$M/model.pt --data runs/data/$D --hist $H --out runs/emb/${M}_h$H
python -m tfm2.downstream --view $V --emb runs/emb/${M}_h$H --pools $P --only_raw_once --nll --name ${M}_h$H
