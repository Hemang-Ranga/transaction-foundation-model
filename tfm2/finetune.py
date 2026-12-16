"""Supervised fine-tuning of a (pre)trained TabLM for fraud detection.

Input per transaction: <BOS> + up to K previous transactions of the same customer + the transaction
(causal, no look-ahead). A linear head on the transaction's final (<EOT>) hidden state gives the logit.
Trained on train-period rows only; validation AP selects the checkpoint (evaluated every --eval_every
steps); the test set is scored once with the selected checkpoint.

Also reports a val-tuned rank blend with the raw-feature XGBoost baseline (seed 0), since a deployed
system would combine both.

Usage: python -m tfm2.finetune --model runs/models/x/model.pt --data runs/data/x --name ft_x [--random_init]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from .downstream import RES, fit_eval, raw_features
from .embed import context_spans, make_batch
from .model import ModelConfig, TabLM


@torch.no_grad()
def predict(model, head, tokens, ss, se, sl, rows, dev, bt=131072):
    model.eval()
    out = np.zeros(len(rows), np.float32)
    order = rows[np.argsort(sl[rows], kind="stable")]
    pos = {r: i for i, r in enumerate(rows)}
    i = 0
    while i < len(order):
        bs = max(1, bt // int(sl[order[i]]))
        idx = order[i:i + bs]
        x = torch.from_numpy(make_batch(tokens, ss, se, idx)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.hidden(x)
        last = torch.as_tensor(sl[idx] - 1, device=dev)
        p = head(h[torch.arange(len(idx), device=dev), last].float()).squeeze(-1).float().cpu().numpy()
        out[[pos[r] for r in idx]] = p
        i += len(idx)
    model.train()
    return out


def main(a):
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    ck = torch.load(a.model, map_location=dev)
    model = TabLM(ModelConfig(**ck["model_cfg"])).to(dev)
    if not a.random_init:
        model.load_state_dict(ck["model"])
    head = nn.Linear(model.cfg.d_model, 1).to(dev)
    d = Path(a.data)
    z = np.load(d / "ieee.npz")
    tokens, offs, doc = z["tokens"], z["offs"], z["doc"]
    rows = pd.read_parquet(d / "ieee_rows.parquet")
    y, split = rows.label.values.astype(np.float32), rows.split.values
    ss, se, sl = context_spans(offs, doc, a.hist, model.cfg.max_len)
    tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": a.lr},
                             {"params": head.parameters(), "lr": a.lr * 10}], weight_decay=0.01)
    rng = np.random.default_rng(a.seed)
    best, log, t0 = (-1, None, None), [], time.time()
    for step in range(1, a.steps + 1):
        idx = rng.choice(tr, a.batch)
        x = torch.from_numpy(make_batch(tokens, ss, se, idx)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.hidden(x)
        last = torch.as_tensor(sl[idx] - 1, device=dev)
        logit = head(h[torch.arange(len(idx), device=dev), last].float()).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logit, torch.from_numpy(y[idx]).to(dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            pv = predict(model, head, tokens, ss, se, sl, va, dev)
            ap = average_precision_score(y[va], pv)
            log.append({"step": step, "loss": round(loss.item(), 4), "val_ap": round(float(ap), 4), "min": round((time.time() - t0) / 60, 1)})
            print(json.dumps(log[-1]), flush=True)
            if ap > best[0]:
                best = (ap, step, (pv, predict(model, head, tokens, ss, se, sl, te, dev)))
    pv, pt = best[2]
    res = {"best_step": best[1], "val_ap": float(best[0]), "test_ap": float(average_precision_score(y[te], pt)),
           "test_auc": float(roc_auc_score(y[te], pt)), "log": log}
    # blend with raw XGBoost (val-tuned weight on ranks); align by TransactionID
    df, X = raw_features("mapped" if "native" not in a.data else "native")
    pos = pd.Series(np.arange(len(df)), index=df.TransactionID.values).loc[rows.TransactionID.values].values
    Xr, yr = X.values[pos], y
    px_te, _ = fit_eval(Xr[tr], yr[tr], Xr[va], yr[va], Xr[te], 0)
    px_va, _ = fit_eval(Xr[tr], yr[tr], Xr[va], yr[va], Xr[va], 0)
    rv = lambda p: rankdata(p) / len(p)
    ws = np.linspace(0, 1, 21)
    w = ws[int(np.argmax([average_precision_score(y[va], (1 - w) * rv(px_va) + w * rv(pv)) for w in ws]))]
    res.update(raw_test_ap=float(average_precision_score(y[te], px_te)), blend_w=float(w),
               blend_test_ap=float(average_precision_score(y[te], (1 - w) * rv(px_te) + w * rv(pt))),
               blend_test_auc=float(roc_auc_score(y[te], (1 - w) * rv(px_te) + w * rv(pt))))
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=1))
    json.dump({"args": vars(a), **res}, open(RES / f"{a.name}_ft.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--random_init", action="store_true")
    ap.add_argument("--hist", type=int, default=15)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
