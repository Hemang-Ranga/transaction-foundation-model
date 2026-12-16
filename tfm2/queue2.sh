#!/bin/bash
# Stage-2 experiment queue 2: epoch-matched fused baseline, held-out losses, native schema, transfer.
waitfor() { for j in "$@"; do while ! grep -q EXIT runs/logs/$j.log 2>/dev/null; do sleep 20; done; done; }
E=tfm2/run_eval.sh; P="python -m tfm2.pretrain"
$P --data runs/data/ieee_fused --out runs/models/ieee_fused_1k --steps 1000
waitfor p_delim p_fused p_open_dt
for m in "ieee_open ieee_open" "ieee_delim ieee_delim" "ieee_fused ieee_fused" "ieee_open_dt ieee_open_dt" "ieee_fused_1k ieee_fused"; do
  set -- $m; python -m tfm2.heldout --model runs/models/$1/model.pt --data runs/data/$2
done
bash $E ieee_fused_1k ieee_fused 15 mapped eot,mean
# native IEEE-CIS schema (45 original columns)
$P --data runs/data/ieee_native_open_dt --out runs/models/native_open_dt --steps 4000
$P --data runs/data/ieee_native_fused --out runs/models/native_fused --steps 4000
bash $E native_open_dt ieee_native_open_dt 4 native eot,mean
bash $E native_fused ieee_native_fused 15 native eot,mean
# transfer from the multi-table corpus (IEEE excluded) — same tokenizer for all three
while ! grep -q EXIT runs/logs/p_corpus.log 2>/dev/null; do sleep 30; done
bash $E corpus_open_dt ieee_zs_open_dt 15 mapped eot,mean
$P --data runs/data/ieee_zs_open_dt --out runs/models/zs_scratch_1k --steps 1000
$P --data runs/data/ieee_zs_open_dt --out runs/models/zs_cont_1k --steps 1000 --init runs/models/corpus_open_dt/model.pt
bash $E zs_scratch_1k ieee_zs_open_dt 15 mapped eot,mean
bash $E zs_cont_1k ieee_zs_open_dt 15 mapped eot,mean
python -m tfm2.report
