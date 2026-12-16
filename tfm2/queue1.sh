#!/bin/bash
# Stage-2 experiment queue 1 (sequential on one GPU). Waits for in-domain pretraining jobs.
waitfor() { for j in "$@"; do while ! grep -q EXIT runs/logs/$j.log 2>/dev/null; do sleep 20; done; done; }
E=tfm2/run_eval.sh
# random-init control (same arch/tokenizer, zero steps)
python -m tfm2.pretrain --data runs/data/ieee_open --out runs/models/ieee_open_rand --steps 0
waitfor p_open p_delim p_fused p_open_dt
# corpus pretraining (runs while the evals below use the GPU lightly)
bash -c "python -m tfm2.pretrain --data runs/data/corpus_open_dt --out runs/models/corpus_open_dt --steps 8000 > runs/logs/p_corpus.log 2>&1; echo EXIT=\$? >> runs/logs/p_corpus.log" &
for m in "ieee_open ieee_open" "ieee_delim ieee_delim" "ieee_fused ieee_fused" "ieee_open_dt ieee_open_dt" "ieee_open_rand ieee_open"; do
  set -- $m; bash $E $1 $2 15 mapped eot,mean,prev
done
# context-length ablation on the open+dt model
for h in 0 3; do bash $E ieee_open_dt ieee_open_dt $h mapped eot,mean; done
wait
