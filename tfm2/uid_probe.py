"""Entity-key probe: does a better customer key make history informative?

uid1 = Stage-1 proxy (card1-5, addr1-2, P_emaildomain)
uid2 = card1 + addr1 + (transaction day - D1)  (D1 = days since account/card start -> account-open date)
Evaluates raw+hist with each key, same XGBoost protocol. Also writes data_ieee/v2/uid2.parquet
(TransactionID -> uid2) so sequence models can be rebuilt on the better key.

Usage: python -m tfm2.uid_probe
"""
import json

import numpy as np
import pandas as pd

from .downstream import RES, evaluate, history_features, raw_features
from .ieee import OUT, RAW


def main():
    tx = pd.read_csv(RAW / "train_transaction.csv", usecols=["TransactionID", "TransactionDT", "card1", "addr1", "D1"])
    d1n = np.floor(tx.TransactionDT / 86400) - tx.D1
    tx["uid2"] = pd.factorize(tx.card1.astype(str) + "_" + tx.addr1.astype(str) + "_" + d1n.astype(str))[0]
    tx[["TransactionID", "uid2"]].to_parquet(OUT / "uid2.parquet")
    out = {}
    for view in ["mapped", "native"]:
        df, X = raw_features(view)
        uid2 = tx.set_index("TransactionID").uid2.loc[df.TransactionID.values].values
        H1 = history_features(df).values
        H2 = history_features(df.assign(user=uid2)).values
        stats = {"uid1_entities": int(df.user.nunique()), "uid2_entities": int(len(np.unique(uid2))),
                 "uid1_tx_per_entity": float(len(df) / df.user.nunique()), "uid2_tx_per_entity": float(len(df) / len(np.unique(uid2)))}
        print(view, stats, flush=True)
        res = evaluate({"raw+hist_uid1": np.hstack([X.values, H1]), "raw+hist_uid2": np.hstack([X.values, H2])},
                       df.label.values, df.split.values)
        out[view] = {"stats": stats, "results": res}
        json.dump({"view": view, "results": res, "stats": stats}, open(RES / f"uid_probe_{view}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
