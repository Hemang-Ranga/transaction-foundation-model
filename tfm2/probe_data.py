"""Quick data audit: IEEE-CIS mapped split + harvested corpus composition.

Usage: python -m tfm2.probe_data
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

for split in ["train", "test"]:
    df = pd.read_parquet(ROOT / "data_ieee/temporal_split" / f"{split}.parquet")
    print(f"== IEEE {split}: {df.shape}")
    print(df.dtypes.to_string())
    print(df.head(3).to_string())
    print("fraud rate:", (df["Is Fraud?"].str.lower() == "yes").mean())
    print("users:", df.User.nunique(), "cards:", df.Card.nunique())
    print("null frac:", df.isna().mean().round(3).to_dict())
    tx_per_user = df.groupby("User").size()
    print("tx/user quantiles:", tx_per_user.quantile([.5, .9, .99, 1.0]).to_dict())

man = json.load(open(ROOT / "data_harvested/manifest.json"))
kinds = Counter("forex" if "forex" in m["dataset_name"] else m["source"] for m in man)
print("\n== corpus composition:", dict(kinds))
for m in man:
    if "forex" not in m["dataset_name"]:
        print(f"{m['dataset_name'][:55]:<55} rows={m['num_rows']:>7} cols={m['num_cols']:>3} {m['columns'][:8]}")
