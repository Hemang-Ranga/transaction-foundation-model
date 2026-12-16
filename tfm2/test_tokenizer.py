"""Unit tests for the V2 tokenizer. Run: python -m pytest tfm2/test_tokenizer.py -q  (or python -m tfm2.test_tokenizer)"""
import numpy as np
import pandas as pd

from .tokenizer import BOS, EOF, EOT, TabTokenizer, TokConfig, name_words


def _corpus():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"amount": rng.lognormal(3, 1, 500), "merchant": rng.choice(["walmart", "amazon"], 500),
                         "card type": rng.choice(["visa", "mastercard", None], 500)})


def _tok(fmt):
    t = TabTokenizer(TokConfig(fmt=fmt, min_value_word_count=1))
    df = _corpus()
    st = t.fit_table(df)
    t.build_vocab({"c": df}, {"c": st})
    return t, df, st


def test_name_words():
    assert name_words("TransactionAmt") == ["transaction", "amt"]
    assert name_words("Merchant Name") == ["merchant", "name"]
    assert name_words("card1") == ["card", "1"]


def test_open_grammar_and_missing_omission():
    t, df, st = _tok("open")
    toks, offs = t.encode_table(df.head(50), "c", st)
    for r in range(50):
        row = toks[offs[r]:offs[r + 1]].tolist()
        assert row[-1] == EOT and BOS not in row
        n_fields = 3 - int(pd.isna(df["card type"].iloc[r]))
        assert row.count(EOF) == n_fields           # missing field omitted, not padded


def test_unseen_schema_is_encoded_not_dropped():
    """V1 bug: unseen columns were silently skipped. V2 must encode every present field."""
    t, _, _ = _tok("open")
    new = pd.DataFrame({"TransactionAmt": [12.5, 300.0], "Merchant Name": ["walmart", "zzz-unseen"], "DeviceInfo": ["SM-G9", "iOS"]})
    toks, offs = t.encode_table(new, "unseen", t.fit_table(new))
    row = toks[offs[0]:offs[1]].tolist()
    assert row.count(EOF) == 3 and row[-1] == EOT
    assert t.tok2id["<F:merchant>"] in row and t.tok2id["<V:walmart>"] in row   # shared word pieces transfer
    assert len(set(toks.tolist())) > 6


def test_multi_token_numeric_makes_eof_nontrivial():
    t, df, st = _tok("open")
    toks, offs = t.encode_table(df[["amount"]].head(3), "c", st)
    row = toks[offs[0]:offs[1]].tolist()
    assert len(row) >= 6        # <F:amount> <Q> <E> <M1> <M2> <EOF> <EOT>


def test_fused_fixed_length():
    t, df, st = _tok("fused")
    toks, offs = t.encode_table(df.head(20), "c", st)
    assert set(np.diff(offs).tolist()) == {3}    # one fused token per field, NULL kept


def test_save_load_roundtrip(tmp_path="."):
    import os, tempfile
    t, df, st = _tok("open")
    p = os.path.join(tempfile.mkdtemp(), "tok.json")
    t.save(p)
    t2 = TabTokenizer.load(p)
    a = t.encode_table(df.head(10), "c", st)[0]
    b = t2.encode_table(df.head(10), "c", st)[0]
    assert (a == b).all()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
