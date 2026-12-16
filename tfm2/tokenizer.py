"""Schema-agnostic transaction tokenizer (V2).

Three serialisation formats, all built from the same column statistics so they can be
compared under identical data / model / budget:

* ``fused``     NVIDIA-TFM-style baseline: one fused token per field (``col=value``),
                fixed column order, missing values get an explicit ``col=<NULL>`` token,
                no delimiters. Transaction embedding = last token.
* ``delimited`` V1 grammar (bug-fixed): ``<FIELD:col> <single value token> <EOF> ... <EOT>``.
                Field identity is a closed per-column token.
* ``open``      V2 grammar: field NAME is spelled with shared word-pieces
                (``TransactionAmt`` -> ``<F:transaction> <F:amt>``), numeric values are
                multi-token (per-column quantile + sign/exponent/mantissa magnitude),
                categorical values are shared word tokens or hashed buckets, then ``<EOF>``;
                transaction ends with ``<EOT>``. Unseen fields/values never collapse to a
                single UNK: every unseen name/value still produces distinct tokens.

In all formats missing fields are omitted (except ``fused``, which needs fixed length).

Column statistics (type, quantile edges) are computed per table from that table's own
unlabelled training rows (`fit_table`); the vocabulary is fitted on the pretraining corpus
(`build_vocab`) and then frozen, so a downstream table is encoded with no label access.
"""
from __future__ import annotations

import json
import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

SPECIALS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<EOF>", "<EOT>", "<F_UNK>", "<V_UNK>", "<NULL>", "<NEG>", "<ZERO>"]
PAD, BOS, EOS, UNK, EOF, EOT = range(6)
TOKEN_CLASSES = ["special", "eof", "eot", "field", "value"]

_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")
_SPLIT = re.compile(r"[^A-Za-z0-9]+")


def name_words(name: str) -> list[str]:
    """'TransactionAmt' -> ['transaction', 'amt']; 'Merchant Name' -> ['merchant', 'name']."""
    return [w.lower() for part in _SPLIT.split(str(name)) for w in _CAMEL.sub(" ", part).split() if w]


def value_words(v: str) -> list[str]:
    return [w for w in _SPLIT.split(str(v).lower()) if w]


def stable_hash(s: str, n: int) -> int:
    return zlib.crc32(s.encode()) % n


def canon(v) -> str:
    """Canonical string of a categorical value (1.0 -> '1')."""
    return str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v)


def is_missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return str(v).strip().lower() in ("", "nan", "none", "null", "<na>", "nat")


@dataclass
class TokConfig:
    fmt: str = "open"                 # open | delimited | fused
    num_bins: int = 16                # per-column quantile bins
    magnitude: bool = True            # open: add sign/exponent/mantissa tokens
    quantile: bool = True             # open: add per-column quantile token
    hash_buckets: int = 2048          # categorical values outside the word vocab
    field_hash_buckets: int = 256     # field words outside the vocab
    max_value_words: int = 3
    min_value_word_count: int = 50    # corpus frequency to enter the value vocab
    max_value_vocab: int = 8000
    max_cat_vocab: int = 2000        # closed formats: values kept per categorical column
    max_cat_unique: int = 32          # numeric column with <= this many distinct values -> categorical
    exp_min: int = -6
    exp_max: int = 12


@dataclass
class ColStat:
    kind: str                         # numeric | categorical
    edges: list = field(default_factory=list)


class TabTokenizer:
    def __init__(self, cfg: TokConfig | None = None):
        self.cfg = cfg or TokConfig()
        self.tok2id: dict[str, int] = {}
        self.id2tok: list[str] = []
        self.tok_class: list[int] = []
        self.frozen = False
        for t in SPECIALS:
            self._add(t, 0)
        self.tok_class[EOF], self.tok_class[EOT] = 1, 2

    # ---------------- vocabulary ----------------
    def _add(self, tok: str, cls: int) -> int:
        if tok not in self.tok2id:
            if self.frozen:
                raise KeyError(tok)
            self.tok2id[tok] = len(self.id2tok)
            self.id2tok.append(tok)
            self.tok_class.append(cls)
        return self.tok2id[tok]

    @property
    def vocab_size(self) -> int:
        return len(self.id2tok)

    def build_vocab(self, tables: dict[str, pd.DataFrame], stats: dict[str, dict[str, ColStat]]):
        """Fit the frozen vocabulary on the pretraining tables (feature columns only)."""
        c = self.cfg
        if c.fmt == "open":
            for i in range(c.num_bins):
                self._add(f"<Q:{i}>", 4)
            for e in range(c.exp_min, c.exp_max + 1):
                self._add(f"<E:{e}>", 4)
            for d in range(10):
                self._add(f"<M1:{d}>", 4)
                self._add(f"<M2:{d}>", 4)
            for i in range(c.hash_buckets):
                self._add(f"<H:{i}>", 4)
            for i in range(c.field_hash_buckets):
                self._add(f"<FH:{i}>", 3)
            fwords, vwords = Counter(), Counter()
            for name, df in tables.items():
                for col in df.columns:
                    fwords.update(name_words(col))
                    if stats[name][col].kind == "categorical":
                        vc = df[col].dropna().map(canon).value_counts()
                        for v, n in vc.items():
                            for w in value_words(v)[: c.max_value_words]:
                                if not w.isdigit():
                                    vwords[w] += n
            for w in sorted(fwords):
                self._add(f"<F:{w}>", 3)
            for w, n in vwords.most_common(c.max_value_vocab):
                if n >= c.min_value_word_count:
                    self._add(f"<V:{w}>", 4)
        else:
            for i in range(c.num_bins):
                self._add(f"<Q:{i}>", 4)
            for name, df in tables.items():
                for col in df.columns:
                    key = f"{name}.{col}"
                    if c.fmt == "delimited":
                        self._add(f"<FIELD:{key}>", 3)
                    st = stats[name][col]
                    if st.kind == "numeric":
                        if c.fmt == "fused":
                            for i in range(c.num_bins):
                                self._add(f"{key}=Q{i}", 4)
                            self._add(f"{key}=<NULL>", 4)
                    else:
                        vc = df[col].dropna().map(canon).value_counts()
                        keep = vc.index[: c.max_cat_vocab]
                        for v in keep:
                            self._add(f"{key}={v}" if c.fmt == "fused" else f"<C:{key}={v}>", 4)
                        if c.fmt == "fused":
                            self._add(f"{key}=<OTHER>", 4)
                            self._add(f"{key}=<NULL>", 4)
        self.frozen = True

    # ---------------- column statistics (per table, unlabelled) ----------------
    def fit_table(self, df: pd.DataFrame) -> dict[str, ColStat]:
        out = {}
        for col in df.columns:
            s = df[col]
            num = pd.to_numeric(s, errors="coerce") if not pd.api.types.is_numeric_dtype(s) else s.astype(float)
            numeric_ok = num.notna().sum() >= 0.98 * s.notna().sum() and s.notna().any()
            if numeric_ok and num.nunique() > self.cfg.max_cat_unique:
                q = np.quantile(num.dropna().values, np.linspace(0, 1, self.cfg.num_bins + 1)[1:-1])
                out[col] = ColStat("numeric", np.unique(q).tolist())
            else:
                out[col] = ColStat("categorical")
        return out

    # ---------------- encoding ----------------
    def _num_tokens(self, x: float, st: ColStat) -> list[str]:
        c = self.cfg
        q = int(np.searchsorted(st.edges, x, side="right"))
        if c.fmt != "open":
            return [f"<Q:{q}>"]
        toks = [f"<Q:{q}>"] if c.quantile else []
        if c.magnitude:
            if x == 0:
                toks.append("<ZERO>")
            else:
                if x < 0:
                    toks.append("<NEG>")
                a = abs(x)
                e = int(math.floor(math.log10(a)))
                m = a / 10 ** e
                d1 = min(int(m), 9)
                d2 = min(int(round((m - d1) * 10)), 9)
                toks += [f"<E:{min(max(e, c.exp_min), c.exp_max)}>", f"<M1:{d1}>", f"<M2:{d2}>"]
        return toks

    def _field_ids(self, table: str, col: str) -> list[int]:
        c = self.cfg
        if c.fmt == "open":
            ids = []
            for w in name_words(col) or ["col"]:
                t = f"<F:{w}>"
                ids.append(self.tok2id[t] if t in self.tok2id else self.tok2id[f"<FH:{stable_hash(w, c.field_hash_buckets)}>"])
            return ids
        return [self.tok2id.get(f"<FIELD:{table}.{col}>", self.tok2id["<F_UNK>"])]

    def _value_ids(self, table: str, col: str, v, st: ColStat) -> list[int]:
        c, t2i = self.cfg, self.tok2id
        try:
            x = float(v) if st.kind == "numeric" else None
        except (TypeError, ValueError):
            x = None
        if x is not None and math.isfinite(x):
            if c.fmt == "fused":
                q = int(np.searchsorted(st.edges, x, side="right"))
                return [t2i.get(f"{table}.{col}=Q{q}", UNK)]
            return [t2i.get(t, UNK) for t in self._num_tokens(x, st)]
        sv = canon(v)
        if c.fmt == "fused":
            return [t2i.get(f"{table}.{col}={sv}", t2i.get(f"{table}.{col}=<OTHER>", UNK))]
        if c.fmt == "delimited":
            return [t2i.get(f"<C:{table}.{col}={sv}>", t2i["<V_UNK>"])]
        ids = []
        for w in value_words(sv)[: c.max_value_words] or [sv]:
            t = f"<V:{w}>"
            ids.append(t2i[t] if t in t2i else t2i[f"<H:{stable_hash(w, c.hash_buckets)}>"])
        return ids

    def encode_table(self, df: pd.DataFrame, table: str, stats: dict[str, ColStat]) -> tuple[np.ndarray, np.ndarray]:
        """Encode every row. Returns (flat token array, row offsets [n_rows+1]).

        Iterates over the INCOMING table's columns (fixes V1 bug), caching per (column, value).
        """
        c = self.cfg
        cols = list(df.columns)
        col_tokens = []   # per column: array(object) of token-id lists (None = missing)
        for col in cols:
            st = stats[col]
            fids = self._field_ids(table, col)
            vals = df[col].values
            codes, uniq = pd.factorize(pd.Series(vals), use_na_sentinel=True)
            enc = []
            for u in uniq:
                if is_missing(u):
                    enc.append(None)
                    continue
                vids = self._value_ids(table, col, u, st)
                enc.append(vids if c.fmt == "fused" else fids + vids + [EOF])
            if c.fmt == "fused":
                null = [self.tok2id.get(f"{table}.{col}=<NULL>", UNK)]
                lut = enc + [null]
            else:
                lut = enc + [None]
            col_tokens.append([lut[k] for k in codes])   # codes == -1 -> last element
        flat, offs = [], [0]
        for r in range(len(df)):
            row = []
            for ct in col_tokens:
                t = ct[r]
                if t is not None:
                    row.extend(t)
            if c.fmt != "fused":
                row.append(EOT)
            flat.extend(row)
            offs.append(len(flat))
        return np.asarray(flat, dtype=np.int32), np.asarray(offs, dtype=np.int64)

    # ---------------- persistence ----------------
    def save(self, path: str):
        json.dump({"cfg": asdict(self.cfg), "id2tok": self.id2tok, "tok_class": self.tok_class}, open(path, "w"))

    @classmethod
    def load(cls, path: str) -> "TabTokenizer":
        d = json.load(open(path))
        t = cls(TokConfig(**d["cfg"]))
        t.id2tok, t.tok_class = d["id2tok"], d["tok_class"]
        t.tok2id = {s: i for i, s in enumerate(t.id2tok)}
        t.frozen = True
        return t
