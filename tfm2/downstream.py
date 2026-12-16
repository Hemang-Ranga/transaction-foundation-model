"""Downstream fraud evaluation on IEEE-CIS (chronological train/val/test split).

Protocol (identical for every feature set):
  XGBoost (hist, CPU 32 threads), lr 0.05, depth 8, subsample/colsample 0.8, min_child_weight 5,
  up to 3000 rounds, early stopping (100) on validation AUPRC; 3 seeds; test AP/AUC
  reported as mean +- std over seeds and a 1000x bootstrap 95% CI of the seed-ensemble.
  Embeddings: PCA-64 fitted on train rows (Stage-1 protocol) unless --full.

Feature sets:
  raw            the view's own columns (Stage-1 baseline)
  raw+hist       raw + causal hand-crafted customer-history features (honest strong baseline)
  emb:<pool>     embedding only
  raw+emb:<pool> raw + embedding
  raw+hist+emb:<pool>

Usage: python -m tfm2.downstream --view mapped --emb runs/emb/x_h15 --name x_h15
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import IEEE_V2, MAPPED_FEATS, load_ieee
from .tokenizer import EOF

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "runs" / "results"
PARAMS = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", device="cpu", nthread=32,
              learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)


def raw_features(view):
    df = pd.read_parquet(IEEE_V2 / f"{view}.parquet")
    feats = MAPPED_FEATS if view == "mapped" else [c for c in df.columns if c not in ("TransactionID", "ts", "user", "card", "split", "label")]
    X = df[feats].copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.factorize(X[c].astype(str))[0].astype(float)   # ordinal; unseen-category safe for trees
    return df, X.astype(np.float32)


def history_features(df):
    """Causal per-customer aggregates computed in chronological order (no future rows)."""
    d = df[["user", "ts", "TransactionID"]].copy()
    d["amt"] = df["Amount"] if "Amount" in df else df["TransactionAmt"]
    d = d.sort_values(["user", "ts", "TransactionID"], kind="stable")
    g = d.groupby("user")
    h = pd.DataFrame(index=d.index)
    h["h_count"] = g.cumcount()
    h["h_dt_prev"] = g.ts.diff()
    h["h_dt_prev2"] = d.ts - g.ts.shift(2)
    prev_amt = g.amt.shift(1)
    h["h_amt_prev"] = prev_amt
    cs = g.amt.cumsum() - d.amt
    h["h_amt_mean"] = cs / h.h_count.replace(0, np.nan)
    h["h_amt_ratio"] = d.amt / h.h_amt_mean
    h["h_same_amt_prev"] = (d.amt == prev_amt).astype(float)
    for w, sec in [("1h", 3600), ("1d", 86400), ("7d", 7 * 86400)]:
        # number of the customer's previous transactions inside the window
        t = d.ts.values; u = d.user.values
        cnt = np.zeros(len(d)); j = 0
        for i in range(len(d)):
            if i == 0 or u[i] != u[i - 1]:
                j = i
            while t[i] - t[j] > sec:
                j += 1
            cnt[i] = i - j
        h[f"h_n_{w}"] = cnt
    return h.sort_index().astype(np.float32)


def nll_features(data_dir, nll):
    """Per-field surprisal: sum of -log p over each field's tokens given the row prefix + history.

    Rows are encoded column-by-column with missing fields omitted, so the j-th <EOF>-delimited
    group of a row is its j-th present column (fused: j-th token = j-th column).
    Returns (n_rows x (C+2)) in DATASET row order: per-column NLL (NaN if missing), total, max.
    """
    meta = json.load(open(Path(data_dir) / "meta.json"))
    t = meta["tables"][0]
    z = np.load(Path(data_dir) / "ieee.npz")
    tokens, offs = z["tokens"], z["offs"]
    n, lens = len(offs) - 1, np.diff(offs)
    df, cols, _ = load_ieee(t["view"], t["dt"], t.get("entity", "uid1"))
    C = len(cols)
    row = np.repeat(np.arange(n), lens)
    v = np.nan_to_num(nll, nan=0.0)
    if t["fmt"] == "fused":
        local = np.arange(len(tokens)) - offs[row]
        P = np.ones((n, C), bool)
    else:
        is_eof = (tokens == EOF).astype(np.int64)
        cum = np.cumsum(is_eof)
        start = np.concatenate([[0], cum[offs[1:-1] - 1]])
        local = cum - is_eof - start[row]
        P = np.stack([~(df[c].isna() | df[c].astype(str).str.strip().str.lower().isin(["", "nan", "none", "null", "<na>", "nat"])).values for c in cols], 1)
    G = np.zeros((n, C + 1), np.float32)
    np.add.at(G, (row, np.minimum(local, C)), v)
    R = np.clip(np.cumsum(P, 1) - 1, 0, C)
    F = np.where(P, np.take_along_axis(G, R, 1), np.nan)
    return np.hstack([F, G.sum(1, keepdims=True), np.nanmax(F, 1, keepdims=True)]).astype(np.float32)


def fit_eval(Xtr, ytr, Xva, yva, Xte, seed):
    p = dict(PARAMS, seed=seed)
    dtr, dva = xgb.DMatrix(Xtr, label=ytr), xgb.DMatrix(Xva, label=yva)
    b = xgb.train(p, dtr, 3000, evals=[(dva, "val")], early_stopping_rounds=100, verbose_eval=False)
    return b.predict(xgb.DMatrix(Xte), iteration_range=(0, b.best_iteration + 1)), b.best_iteration


def bootstrap_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    aps = [average_precision_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))]


def evaluate(sets, y, split, seeds=(0, 1, 2)):
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    out = {}
    for name, X in sets.items():
        preds, aps, aucs, its = [], [], [], []
        for s in seeds:
            p, it = fit_eval(X[tr], y[tr], X[va], y[va], X[te], s)
            preds.append(p); its.append(it)
            aps.append(average_precision_score(y[te], p)); aucs.append(roc_auc_score(y[te], p))
        ens = np.mean(preds, 0)
        out[name] = {"dim": int(X.shape[1]), "ap_mean": float(np.mean(aps)), "ap_std": float(np.std(aps)),
                     "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                     "ap_ens": float(average_precision_score(y[te], ens)), "ap_ens_ci95": bootstrap_ci(y[te], ens),
                     "best_iter": its}
        print(f"{name:<28} d={X.shape[1]:>4}  AP {np.mean(aps):.4f}±{np.std(aps):.4f}  AUC {np.mean(aucs):.4f}±{np.std(aucs):.4f}", flush=True)
    return out


def main(a):
    df, Xraw = raw_features(a.view)
    y, split = df.label.values, df.split.values
    sets = {"raw": Xraw.values}
    H = None
    if a.hist_baseline or not a.emb:
        H = history_features(df).values
        sets["raw+hist"] = np.hstack([Xraw.values, H])
    if a.emb:
        e = Path(a.emb)
        rows = pd.read_parquet(Path(json.load(open(e / "meta.json"))["data"]) / "ieee_rows.parquet")
        pos = pd.Series(np.arange(len(rows)), index=rows.TransactionID.values).loc[df.TransactionID.values].values
        z = np.load(e / "emb.npz")
        if a.only_raw_once:
            sets = {}
        for pool in a.pools.split(","):
            E = z[pool][pos].astype(np.float32)
            if not a.full:
                E = PCA(64, random_state=0).fit(E[split == "train"]).transform(E).astype(np.float32)
            sets[f"emb:{pool}"] = E
            sets[f"raw+emb:{pool}"] = np.hstack([Xraw.values, E])
            if H is not None:
                sets[f"raw+hist+emb:{pool}"] = np.hstack([Xraw.values, H, E])
        if "nll" in z.files and a.nll:
            S = nll_features(json.load(open(e / "meta.json"))["data"], z["nll"])[pos]
            sets["nll"] = S
            sets["raw+nll"] = np.hstack([Xraw.values, S])
            sets[f"raw+nll+emb:{a.pools.split(',')[0]}"] = np.hstack([Xraw.values, S, sets[f"emb:{a.pools.split(',')[0]}"]])
    res = evaluate(sets, y, split)
    RES.mkdir(parents=True, exist_ok=True)
    json.dump({"view": a.view, "emb": a.emb, "full": a.full, "results": res}, open(RES / f"{a.name}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="mapped")
    ap.add_argument("--emb", default=None)
    ap.add_argument("--pools", default="eot,mean")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--hist_baseline", action="store_true")
    ap.add_argument("--nll", action="store_true", help="add generative surprisal feature sets")
    ap.add_argument("--only_raw_once", action="store_true", help="skip raw / raw+hist (already reported)")
    ap.add_argument("--name", required=True)
    main(ap.parse_args())
