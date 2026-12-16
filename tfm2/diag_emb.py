"""Diagnostics for 'raw + embedding < raw'.

(1) PCA width ablation (8 / 16 / 64 components) for raw+emb;
(2) linear probe (logistic regression on standardised full embeddings) — representation quality
    without tree-model idiosyncrasies;
(3) test AP split by whether the customer (uid1) was seen in the training period.

Usage: python -m tfm2.diag_emb --emb runs/emb/ieee_open_h15 --name diag_open
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .downstream import RES, fit_eval, raw_features


def main(a):
    df, X = raw_features("mapped")
    y, split = df.label.values, df.split.values
    e = Path(a.emb)
    rows = pd.read_parquet(Path(json.load(open(e / "meta.json"))["data"]) / "ieee_rows.parquet")
    pos = pd.Series(np.arange(len(rows)), index=rows.TransactionID.values).loc[df.TransactionID.values].values
    E = np.load(e / "emb.npz")[a.pool][pos].astype(np.float32)
    tr, va, te = split == "train", split == "val", split == "test"
    seen = np.isin(df.user.values, df.user.values[tr])
    out = {"test_frac_seen_customer": float(seen[te].mean())}

    def ap_parts(p):
        yt, s = y[te], seen[te]
        return {"ap": float(average_precision_score(yt, p)), "ap_seen": float(average_precision_score(yt[s], p[s])),
                "ap_unseen": float(average_precision_score(yt[~s], p[~s])), "auc": float(roc_auc_score(yt, p))}

    p, _ = fit_eval(X.values[tr], y[tr], X.values[va], y[va], X.values[te], 0)
    out["raw"] = ap_parts(p)
    for k in (8, 16, 64):
        Z = PCA(k, random_state=0).fit(E[tr]).transform(E).astype(np.float32)
        p, _ = fit_eval(np.hstack([X.values, Z])[tr], y[tr], np.hstack([X.values, Z])[va], y[va], np.hstack([X.values, Z])[te], 0)
        out[f"raw+emb_pca{k}"] = ap_parts(p)
        print(k, out[f"raw+emb_pca{k}"], flush=True)
    sc = StandardScaler().fit(E[tr])
    lr = LogisticRegression(max_iter=500, C=0.1).fit(sc.transform(E[tr]), y[tr])
    out["linear_probe_full"] = ap_parts(lr.predict_proba(sc.transform(E[te]))[:, 1])
    print(json.dumps(out, indent=1))
    json.dump(out, open(RES / f"{a.name}_diag.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--pool", default="mean")
    ap.add_argument("--name", required=True)
    main(ap.parse_args())
