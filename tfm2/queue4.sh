#!/bin/bash
# queue 4: entity-resolved sequences (uid2) for the open+velocity model
python -m tfm2.data ieee --view mapped --fmt open --dt --entity uid2 --out runs/data/ieee_open_dt_uid2
python -m tfm2.pretrain --data runs/data/ieee_open_dt_uid2 --out runs/models/ieee_open_dt_uid2 --steps 4000
python -m tfm2.heldout --model runs/models/ieee_open_dt_uid2/model.pt --data runs/data/ieee_open_dt_uid2
bash tfm2/run_eval.sh ieee_open_dt_uid2 ieee_open_dt_uid2 15 mapped eot,mean
