"""Label-efficiency curve: downstream AP when only a fraction of training-period LABELS is available.

The FM is pretrained without labels on all train-period transactions; the classifier sees a random
fraction f of labelled train rows (same subsample for every feature set; 3 seeds = 3 subsamples).

Usage: python -m tfm2.label_eff --emb runs/emb/ieee_open_dt_h15 --pool eot --name le_open_dt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

from .downstream import RES, fit_eval, raw_features

FRACS = (0.01, 0.03, 0.1, 0.3, 1.0)


def main(a):
    df, X = raw_features(a.view)
    y, split = df.label.values, df.split.values
    e = Path(a.emb)
    rows = pd.read_parquet(Path(json.load(open(e / "meta.json"))["data"]) / "ieee_rows.parquet")
    pos = pd.Series(np.arange(len(rows)), index=rows.TransactionID.values).loc[df.TransactionID.values].values
    E = np.load(e / "emb.npz")[a.pool][pos].astype(np.float32)
    tr_idx, va, te = np.where(split == "train")[0], split == "val", split == "test"
    E = PCA(64, random_state=0).fit(E[tr_idx]).transform(E).astype(np.float32)
    sets = {"raw": X.values, "emb": E, "raw+emb": np.hstack([X.values, E])}
    out = {}
    for f in FRACS:
        out[f] = {}
        for name, F in sets.items():
            aps = []
            for s in range(3):
                sub = np.random.default_rng(s).choice(tr_idx, int(f * len(tr_idx)), replace=False)
                p, _ = fit_eval(F[sub], y[sub], F[va], y[va], F[te], s)
                aps.append(average_precision_score(y[te], p))
            out[f][name] = [float(np.mean(aps)), float(np.std(aps))]
            print(f"frac={f:<5} {name:<8} AP {np.mean(aps):.4f}±{np.std(aps):.4f}", flush=True)
    json.dump({"emb": a.emb, "pool": a.pool, "curve": out}, open(RES / f"{a.name}_labeleff.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--pool", default="eot")
    ap.add_argument("--view", default="mapped")
    ap.add_argument("--name", required=True)
    main(ap.parse_args())
