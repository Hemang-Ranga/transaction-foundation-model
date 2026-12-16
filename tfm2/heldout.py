"""Held-out next-token loss per token class on windows that START at validation-period transactions
(never used for pretraining). Detects memorisation that training loss hides.

Usage: python -m tfm2.heldout --model runs/models/x/model.pt --data runs/data/x
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .model import ModelConfig, TabLM
from .pretrain import WindowSampler
from .tokenizer import PAD, TOKEN_CLASSES


@torch.no_grad()
def main(a):
    dev = torch.device("cuda")
    ck = torch.load(a.model, map_location=dev)
    model = TabLM(ModelConfig(**ck["model_cfg"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    rows = pd.read_parquet(Path(a.data) / "ieee_rows.parquet")
    res = {}
    for split in ("train", "val"):
        s = WindowSampler(a.data, ck["model_cfg"]["max_len"], seed=123, split_rows={"ieee": np.where(rows.split.values == split)[0]})
        cls_t = torch.tensor(ck["tokenizer"]["tok_class"], device=dev)
        tot = torch.zeros(len(TOKEN_CLASSES), device=dev); cnt = torch.zeros_like(tot)
        for _ in range(a.batches):
            x = s.batch(64).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x[:, :-1])
            tgt = x[:, 1:].reshape(-1)
            l = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt, reduction="none")
            m = tgt != PAD
            c = cls_t[tgt]
            for k in range(len(TOKEN_CLASSES)):
                sel = m & (c == k)
                tot[k] += l[sel].sum(); cnt[k] += sel.sum()
        res[split] = {TOKEN_CLASSES[k]: round(float(tot[k] / cnt[k]), 4) for k in range(len(TOKEN_CLASSES)) if cnt[k] > 0}
        res[split]["all"] = round(float(tot.sum() / cnt.sum()), 4)
    out = Path(a.model).parent / "heldout.json"
    json.dump(res, open(out, "w"), indent=1)
    print(a.model, json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--batches", type=int, default=30)
    main(ap.parse_args())
