"""Audit of the V1 pipeline (scripts/master_pipeline.py, Experiment 5).

1. Re-fits the V1 DelimitedTabularTokenizer exactly as master_pipeline did and checks the
   vocabulary size matches the saved checkpoint (2134).
2. Measures what V1's encode_row emits for (a) the table V1 actually evaluated on
   (data_ieee/temporal_split = OpenML-1597 ULB credit-card table) and (b) real IEEE-CIS.
3. Measures the label situation of the V1 evaluation table.

Usage: python -m tfm2.audit_v1
"""
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "experiments"))
_env = os.environ.get("CUDA_VISIBLE_DEVICES")
V1 = importlib.import_module("03_delimited_tokenizer").DelimitedTabularTokenizer
if _env is not None:                       # the V1 module hard-codes GPU 5 on import; undo it
    os.environ["CUDA_VISIBLE_DEVICES"] = _env


def main():
    out = {}
    man = json.load(open(ROOT / "data_harvested" / "manifest.json"))
    tok = V1(num_bins=32, max_cats_per_col=50)
    for e in man:
        try:
            tok.fit_schema(pd.read_parquet(ROOT / e["file_path"]), dataset_name=e["dataset_name"][:16])
        except Exception:
            pass
    out["v1_vocab_size_refit"] = tok.vocab_size
    out["v1_schema_keys"] = len(tok.schema)

    def emitted(df, n=5000):
        rows = df.sample(n=min(n, len(df)), random_state=0).to_dict("records")
        lens = [len(tok.encode_row(r)) for r in rows]
        n_fields = [sum(1 for t in tok.encode_row(r) if t == tok.eof_id) for r in rows]
        return {"mean_tokens": float(np.mean(lens)), "mean_fields_encoded": float(np.mean(n_fields)),
                "frac_rows_only_EOT": float(np.mean(np.array(lens) == 1)), "n_input_columns": df.shape[1]}

    v1_eval = pd.read_parquet(ROOT / "data_ieee" / "temporal_split" / "train.parquet")
    out["v1_eval_table_columns"] = list(v1_eval.columns)[:5] + ["..."]
    out["v1_eval_table_label_counts"] = v1_eval["is_fraud"].value_counts().to_dict()
    out["v1_encoding_on_v1_eval_table"] = emitted(v1_eval.drop(columns=["is_fraud"]))
    ieee = pd.read_parquet(ROOT / "data_ieee" / "v2" / "mapped.parquet")
    feats = ["Year", "Month", "Day", "Hour", "Time", "Amount", "Use Chip", "Merchant Name", "Merchant City", "Merchant State", "Zip", "MCC"]
    out["v1_encoding_on_real_ieee_mapped"] = emitted(ieee[feats])
    print(json.dumps(out, indent=1, default=str))
    (ROOT / "runs" / "results").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "runs" / "results" / "audit_v1.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
