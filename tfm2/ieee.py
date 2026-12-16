"""IEEE-CIS preprocessing from the raw Kaggle files (train_transaction + train_identity).

Produces two views with the SAME chronological split as Stage 1
(`01_ieee_dataset_baseline.py`: train < 2018-04-21 <= val < 2018-05-11 <= test,
reference date 2017-12-01):

* ``mapped``: the 12-field TabFormer-style schema used in Stage 1 (comparable to
  the Stage-1 numbers: raw XGBoost test AP 0.1657).
* ``native``: original IEEE-CIS column names and values (no hand mapping), restricted
  to the core non-V columns. This is the schema-agnostic setting: no field is renamed.

Usage: python -m tfm2.ieee
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data_ieee" / "raw"
OUT = ROOT / "data_ieee" / "v2"
REF = pd.Timestamp("2017-12-01")
TRAIN_END, VAL_END = pd.Timestamp("2018-04-21"), pd.Timestamp("2018-05-11")

USER_COLS = ["card1", "card2", "card3", "card4", "card5", "addr1", "addr2", "P_emaildomain"]
CARD_COLS = ["card1", "card2", "card3", "card4", "card5"]
# Core native columns: everything except the 339 Vesta V-features and sparse id_ block.
NATIVE_COLS = (["TransactionAmt", "ProductCD"] + [f"card{i}" for i in range(1, 7)]
               + ["addr1", "addr2", "dist1", "P_emaildomain", "R_emaildomain"]
               + [f"C{i}" for i in range(1, 15)] + ["D1", "D2", "D3", "D4", "D10", "D11", "D15"]
               + [f"M{i}" for i in range(1, 10)] + ["DeviceType", "DeviceInfo"])


def _key(df, cols):
    return df[cols].astype(str).agg("_".join, axis=1)


def main():
    tx = pd.read_csv(RAW / "train_transaction.csv")
    idt = pd.read_csv(RAW / "train_identity.csv")
    df = tx.merge(idt, on="TransactionID", how="left").sort_values("TransactionDT", kind="stable")
    ts = REF + pd.to_timedelta(df["TransactionDT"], unit="s")
    split = np.where(ts < TRAIN_END, "train", np.where(ts < VAL_END, "val", "test"))

    base = pd.DataFrame({
        "TransactionID": df["TransactionID"].values,
        "ts": df["TransactionDT"].values,          # seconds, used for ordering / time deltas
        "user": pd.factorize(_key(df.fillna({c: -1 for c in USER_COLS}), USER_COLS))[0],
        "card": pd.factorize(_key(df.fillna({c: -1 for c in CARD_COLS}), CARD_COLS))[0],
        "split": split,
        "label": df["isFraud"].values.astype(np.int8),
    })

    mapped = base.copy()
    mapped["Year"], mapped["Month"], mapped["Day"], mapped["Hour"] = ts.dt.year.values, ts.dt.month.values, ts.dt.day.values, ts.dt.hour.values
    mapped["Time"] = ts.dt.strftime("%H:%M").values
    mapped["Amount"] = df["TransactionAmt"].values
    mapped["Use Chip"] = df["ProductCD"].values
    mapped["Merchant Name"] = df["card1"].astype(str).values
    mapped["Merchant City"] = df["P_emaildomain"].values
    mapped["Merchant State"] = df["card4"].values
    mapped["Zip"] = df["addr1"].values
    mapped["MCC"] = df["card6"].values

    native = pd.concat([base.reset_index(drop=True), df[NATIVE_COLS].reset_index(drop=True)], axis=1)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, d in [("mapped", mapped), ("native", native)]:
        d.to_parquet(OUT / f"{name}.parquet", index=False)
        stats = d.groupby("split").label.agg(["size", "sum", "mean"])
        print(f"{name}: {d.shape}\n{stats}")


if __name__ == "__main__":
    main()
