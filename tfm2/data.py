"""Build tokenised datasets (token streams + row offsets) for pretraining and embedding.

A *dataset* = one tokenizer + one or more encoded tables, saved under runs/data/<name>/:
  tokenizer.json, meta.json, <table>.npz (tokens, offs, doc, rowid)

Rows of entity tables (IEEE users, card holders, accounts) are ordered by (entity, time)
so a context window holds a customer's chronological history; non-entity tables are
shuffled rows. `<BOS>` is prepended to each training window, never inside a row.

Usage:
  python -m tfm2.data ieee --view mapped --fmt open [--dt] --out runs/data/ieee_open
  python -m tfm2.data corpus --fmt open [--dt] --out runs/data/corpus_open
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tokenizer import TabTokenizer, TokConfig

ROOT = Path(__file__).resolve().parent.parent
IEEE_V2 = ROOT / "data_ieee" / "v2"
MAPPED_FEATS = ["Year", "Month", "Day", "Hour", "Time", "Amount", "Use Chip", "Merchant Name",
                "Merchant City", "Merchant State", "Zip", "MCC"]
# corpus tables with a customer key -> (entity column, time column)
ENTITY = {
    "hf_dazzle_nu_cis435_creditcardfrauddetection": ("cc_num", "trans_date_trans_time"),
    "hf_electricsheepafrica_nigerian_banking_card_trans": ("card_id", "timestamp"),
    "hf_electricsheepafrica_nigerian_banking_retail_tra": ("account_id", "timestamp"),
    "anchor_paysim": ("nameDest", "step"),
}
MAX_FOREX = 3


# ------------------------------------------------------------------ helpers
def add_dt(df: pd.DataFrame, ent: str, ts: pd.Series, name="seconds since previous") -> pd.DataFrame:
    """Velocity field: time since the same entity's previous transaction (missing for first)."""
    df = df.copy()
    df[name] = ts.groupby(df[ent].values).diff().values
    return df


def order_by_entity(df, ent, ts, seed=0):
    key = pd.DataFrame({"e": df[ent].values, "t": ts.values, "i": np.arange(len(df))})
    idx = key.sort_values(["e", "t", "i"], kind="stable").i.values
    return df.iloc[idx].reset_index(drop=True), pd.factorize(df[ent].values[idx])[0]


def encode(tok, df_feats, table, stats, doc, rowid, out_dir):
    toks, offs = tok.encode_table(df_feats, table, stats)
    np.savez(out_dir / f"{table}.npz", tokens=toks, offs=offs, doc=doc.astype(np.int64), rowid=rowid.astype(np.int64))
    return {"table": table, "rows": len(df_feats), "tokens": int(len(toks)),
            "tokens_per_row": float(len(toks) / max(1, len(df_feats))), "cols": list(df_feats.columns)}


# ------------------------------------------------------------------ IEEE
def load_ieee(view: str, dt: bool, entity: str = "uid1"):
    """Return (ordered df, feature columns, doc ids). Rows sorted by (customer, time).

    entity: uid1 = Stage-1 proxy (card1-5, addr1-2, P_emaildomain); uid2 = card1 + addr1 + account-open day.
    """
    df = pd.read_parquet(IEEE_V2 / f"{view}.parquet")
    if entity == "uid2":
        u = pd.read_parquet(IEEE_V2 / "uid2.parquet").set_index("TransactionID").uid2
        df["user"] = u.loc[df.TransactionID.values].values
    df, doc = order_by_entity(df, "user", df["ts"])
    feats = MAPPED_FEATS if view == "mapped" else [c for c in df.columns if c not in ("TransactionID", "ts", "user", "card", "split", "label")]
    if dt:
        df = add_dt(df, "user", df["ts"])
        feats = feats + ["seconds since previous"]
    return df, feats, doc


def build_ieee(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df, feats, doc = load_ieee(args.view, args.dt, args.entity)
    if args.tokenizer:   # frozen tokenizer from a corpus dataset (zero-shot / transfer)
        tok = TabTokenizer.load(args.tokenizer)
    else:
        tok = TabTokenizer(TokConfig(fmt=args.fmt, magnitude=not args.no_magnitude, quantile=not args.no_quantile))
    train = df[df.split == "train"][feats]
    stats = tok.fit_table(train)                     # unlabelled train rows only
    if not tok.frozen:
        tok.build_vocab({"ieee": train}, {"ieee": stats})
    tok.save(out / "tokenizer.json")
    meta = encode(tok, df[feats], "ieee", stats, doc, np.arange(len(df)), out)
    # row-order bookkeeping for downstream alignment
    df[["TransactionID", "split", "label", "user"]].to_parquet(out / "ieee_rows.parquet")
    meta.update(view=args.view, fmt=tok.cfg.fmt, dt=args.dt, entity=args.entity, vocab=tok.vocab_size,
                train_rows=int((df.split == "train").sum()))
    json.dump({"tables": [meta], "tokenizer": tok.cfg.__dict__}, open(out / "meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1)[:2000])


# ------------------------------------------------------------------ corpus
def load_corpus(dt: bool, seed=0):
    man = json.load(open(ROOT / "data_harvested" / "manifest.json"))
    tables, seen, n_forex, log = {}, set(), 0, []
    for m in man:
        name = m["dataset_name"]
        df = pd.read_parquet(ROOT / m["file_path"])
        sig = hashlib.md5(("|".join(sorted(c.lower() for c in df.columns)) + str(len(df))).encode()).hexdigest()
        if "forex" in name:
            n_forex += 1
            if n_forex > MAX_FOREX:
                log.append((name, "skip: forex cap")); continue
        if sig in seen or "ieee" in name.lower():
            log.append((name, "skip: duplicate schema")); continue
        seen.add(sig)
        tables[name] = df
    pay = ROOT / "data_anchor" / "paysim" / "paysim.csv"
    if pay.exists():
        p = pd.read_csv(pay)
        tables["anchor_paysim"] = p.sample(n=min(400_000, len(p)), random_state=seed)
    out = {}
    rng = np.random.default_rng(seed)
    for name, df in tables.items():
        if name in ENTITY:
            ent, tcol = ENTITY[name]
            ts = pd.to_numeric(df[tcol], errors="coerce") if name == "anchor_paysim" else pd.to_datetime(df[tcol], errors="coerce").astype("int64") // 10**9
            df = df.assign(__ts=ts.values)
            df, doc = order_by_entity(df, ent, df["__ts"])
            if dt:
                df = add_dt(df, ent, df["__ts"])
            drop = {ent, tcol, "__ts"}
        else:
            df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
            doc = np.arange(len(df)) // 64          # pseudo-documents of 64 random rows
            drop = set()
        # drop identifier-like columns (unique strings) — they carry no transferable signal
        for c in df.columns:
            s = df[c]
            if not pd.api.types.is_numeric_dtype(s) and s.nunique() > 0.5 * len(s):
                drop.add(c)
        out[name] = (df.drop(columns=[c for c in drop if c in df.columns]), doc)
    return out, log


def build_corpus(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tables, log = load_corpus(args.dt)
    tok = TabTokenizer(TokConfig(fmt=args.fmt, magnitude=not args.no_magnitude, quantile=not args.no_quantile))
    stats = {n: tok.fit_table(df) for n, (df, _) in tables.items()}
    tok.build_vocab({n: df for n, (df, _) in tables.items()}, stats)
    tok.save(out / "tokenizer.json")
    metas = []
    for n, (df, doc) in tables.items():
        metas.append(encode(tok, df, n, stats[n], doc, np.arange(len(df)), out))
        print(f"{n[:50]:<50} rows={metas[-1]['rows']:>7} tok/row={metas[-1]['tokens_per_row']:.1f}")
    json.dump({"tables": metas, "skipped": log, "tokenizer": tok.cfg.__dict__, "vocab": tok.vocab_size},
              open(out / "meta.json", "w"), indent=1)
    print("tables", len(metas), "vocab", tok.vocab_size, "tokens", sum(m["tokens"] for m in metas))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ieee", "corpus"])
    ap.add_argument("--view", default="mapped")
    ap.add_argument("--fmt", default="open")
    ap.add_argument("--dt", action="store_true")
    ap.add_argument("--no-magnitude", action="store_true")
    ap.add_argument("--no-quantile", action="store_true")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--entity", default="uid1", choices=["uid1", "uid2"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (build_ieee if a.what == "ieee" else build_corpus)(a)
