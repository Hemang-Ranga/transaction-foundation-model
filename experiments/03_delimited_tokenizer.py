#!/usr/bin/env python3
"""
Delimited Tabular Tokenizer for Native Tabular Foundation Models
Author: Hemang Ranga (M.Tech Thesis)
Experiment 3 Prototype Component

Serializes tabular rows into delimited variable-length sequences:
  <BOS> <FIELD_1> VALUE_1 <EOF> <FIELD_2> VALUE_2 <EOF> ... <EOT>

Key Capabilities:
1. Dynamic Field Delimiter (<EOF>): Explicit boundary separating field values.
2. End-of-Transaction Delimiter (<EOT>): Marks completion of an entire row/transaction.
3. Numerical Binning / Quantization: Quantile or uniform binning into discrete tokens.
4. Categorical Vocabulary: Maps string/categorical features into discrete tokens.
5. Dynamic Omission: Missing/null fields are omitted cleanly without padding distortion.
6. Sequence Packing: Packs variable-length transactions into fixed sequences for Causal LM.
"""

import os
import re
import math
import unittest
from typing import List, Dict, Any, Optional, Union, Tuple
import numpy as np
import pandas as pd

# Enforce server safety
os.environ["CUDA_VISIBLE_DEVICES"] = "5"


class DelimitedTabularTokenizer:
    """
    Delimited Tabular Tokenizer with explicit <EOF> (End of Field)
    and <EOT> (End of Transaction) tokens.
    """

    # Special token definitions
    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    UNK_TOKEN = "<UNK>"
    EOF_TOKEN = "<EOF>"  # End of Field delimiter
    EOT_TOKEN = "<EOT>"  # End of Transaction delimiter
    UNK_FIELD_TOKEN = "<FIELD_UNK>"

    def __init__(self, num_bins: int = 32, max_cats_per_col: int = 500):
        """
        Args:
            num_bins: Number of quantile bins for numerical feature quantization.
            max_cats_per_col: Maximum unique categorical values retained per column.
        """
        self.num_bins = num_bins
        self.max_cats_per_col = max_cats_per_col

        # Vocabulary storage
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

        # Feature schema tracking
        # column_name -> {"type": "numeric" | "categorical", "bins": np.ndarray, "cats": set}
        self.schema: Dict[str, Dict[str, Any]] = {}

        # Initialize special tokens
        self._init_special_tokens()

    def _init_special_tokens(self):
        special_tokens = [
            self.PAD_TOKEN,      # 0
            self.BOS_TOKEN,      # 1
            self.EOS_TOKEN,      # 2
            self.UNK_TOKEN,      # 3
            self.EOF_TOKEN,      # 4
            self.EOT_TOKEN,      # 5
            self.UNK_FIELD_TOKEN # 6
        ]
        for token in special_tokens:
            self._add_token(token)

        # Pre-register global numerical bin tokens: <BIN_0> .. <BIN_{num_bins-1}>
        for b in range(self.num_bins):
            self._add_token(f"<BIN_{b}>")

    def _add_token(self, token: str) -> int:
        if token not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
            return idx
        return self.token_to_id[token]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[self.EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.UNK_TOKEN]

    @property
    def eof_id(self) -> int:
        return self.token_to_id[self.EOF_TOKEN]

    @property
    def eot_id(self) -> int:
        return self.token_to_id[self.EOT_TOKEN]

    def _field_token_name(self, col: str) -> str:
        clean = re.sub(r"[^\w]", "_", str(col)).strip("_").upper()
        return f"<FIELD_{clean}>"

    def fit_schema(self, df: pd.DataFrame, dataset_name: Optional[str] = None):
        """
        Fit tokenizer schema on a DataFrame:
        - Registers field tokens for all columns.
        - Calculates quantile bin edges for numeric features.
        - Learns high-frequency categories for categorical features.
        """
        prefix = f"{dataset_name}_" if dataset_name else ""

        for col in df.columns:
            field_tok = self._field_token_name(f"{prefix}{col}" if dataset_name else col)
            self._add_token(field_tok)

            series = df[col]
            # Determine if numeric or categorical
            is_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

            if is_numeric:
                # Compute quantile bin edges
                vals = series.dropna().to_numpy()
                if len(vals) > 0 and len(np.unique(vals)) > 1:
                    percentiles = np.linspace(0, 100, self.num_bins + 1)
                    bin_edges = np.nanpercentile(vals, percentiles)
                    # Deduplicate in case of repeated values
                    bin_edges = np.unique(bin_edges)
                else:
                    bin_edges = np.array([0.0, 1.0])

                self.schema[col] = {
                    "type": "numeric",
                    "field_token": field_tok,
                    "bin_edges": bin_edges,
                }
            else:
                # Categorical
                counts = series.dropna().astype(str).value_counts()
                top_cats = counts.head(self.max_cats_per_col).index.tolist()

                cat_tokens = {}
                for cat_val in top_cats:
                    # Sanitize category string
                    safe_cat = re.sub(r"[^\w]", "_", str(cat_val)).strip("_")
                    if not safe_cat:
                        safe_cat = "EMPTY"
                    cat_tok = f"<CAT_{safe_cat[:32]}>"
                    self._add_token(cat_tok)
                    cat_tokens[str(cat_val)] = cat_tok

                self.schema[col] = {
                    "type": "categorical",
                    "field_token": field_tok,
                    "cat_tokens": cat_tokens,
                }

    def quantize_numeric(self, col: str, val: float) -> str:
        """Map a numeric value into a discrete bin token <BIN_k>."""
        if math.isnan(val) or pd.isna(val):
            return self.UNK_TOKEN
        
        edges = self.schema[col]["bin_edges"]
        if len(edges) <= 1:
            return "<BIN_0>"
        # np.digitize returns 1 to len(edges)
        bin_idx = int(np.digitize(val, edges) - 1)
        bin_idx = max(0, min(bin_idx, self.num_bins - 1))
        return f"<BIN_{bin_idx}>"

    def tokenize_categorical(self, col: str, val: Any) -> str:
        """Map a categorical value into a category token or <UNK>."""
        val_str = str(val).strip()
        if not val_str or pd.isna(val) or val_str.lower() in ("nan", "none", "null", "<na>"):
            return self.UNK_TOKEN
        
        cat_map = self.schema[col]["cat_tokens"]
        return cat_map.get(val_str, self.UNK_TOKEN)

    def encode_row(self, row: Union[Dict[str, Any], pd.Series], omit_missing: bool = True) -> List[int]:
        """
        Encode a single row / transaction dictionary into token IDs:
        Format: <FIELD_1> VALUE_1 <EOF> <FIELD_2> VALUE_2 <EOF> ... <EOT>
        """
        tokens: List[int] = []

        # Iterate through schema columns
        for col, col_info in self.schema.items():
            if isinstance(row, dict):
                if col not in row:
                    continue
                val = row[col]
            else:
                if col not in row.index:
                    continue
                val = row[col]

            # Dynamic omission of missing fields
            if pd.isna(val) or val is None or val == "" or str(val).lower() in ("nan", "none", "null", "<na>"):
                if omit_missing:
                    continue

            field_tok = col_info["field_token"]
            field_id = self.token_to_id.get(field_tok, self.token_to_id[self.UNK_FIELD_TOKEN])

            # Determine value token
            if col_info["type"] == "numeric":
                try:
                    num_val = float(val)
                    val_tok = self.quantize_numeric(col, num_val)
                except (ValueError, TypeError):
                    val_tok = self.UNK_TOKEN
            else:
                val_tok = self.tokenize_categorical(col, val)

            val_id = self.token_to_id.get(val_tok, self.token_to_id[self.UNK_TOKEN])

            # Append bipartite pair with explicit End of Field delimiter (<EOF>)
            tokens.append(field_id)
            tokens.append(val_id)
            tokens.append(self.eof_id)

        # Terminate transaction with End of Transaction delimiter (<EOT>)
        tokens.append(self.eot_id)
        return tokens

    def decode_tokens(self, token_ids: List[int]) -> List[str]:
        """Decode token IDs back into string representation."""
        return [self.id_to_token.get(idx, f"<UNKNOWN_{idx}>") for idx in token_ids]

    def pack_sequences(
        self,
        rows: List[Union[Dict[str, Any], pd.Series]],
        seq_length: int = 256,
    ) -> Dict[str, List[int]]:
        """
        Pack variable-length transactions into fixed training sequences for Causal LM.
        Includes BOS at start, packs transactions sequentially, pads trailing space.
        Labels are shifted by 1 with padding mapped to -100 for CrossEntropyLoss ignore.
        """
        seq = [self.bos_id]
        packed_count = 0

        for row in rows:
            row_tokens = self.encode_row(row)
            # If adding this row exceeds max sequence length, stop packing
            if len(seq) + len(row_tokens) > seq_length:
                break
            seq.extend(row_tokens)
            packed_count += 1

        # Pad to seq_length + 1 so shifted input and labels both have length seq_length
        while len(seq) < seq_length + 1:
            seq.append(self.pad_id)

        # Truncate if somehow exceeded
        seq = seq[: seq_length + 1]

        input_ids = seq[:-1]
        labels = seq[1:].copy()

        # Mask pad tokens in labels with -100
        for i in range(len(labels)):
            if labels[i] == self.pad_id:
                labels[i] = -100

        attention_mask = [1 if t != self.pad_id else 0 for t in input_ids]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "num_packed_rows": packed_count,
        }


# ======================================================================
# Unit Tests
# ======================================================================
class TestDelimitedTabularTokenizer(unittest.TestCase):
    def setUp(self):
        data = {
            "amount": [10.5, 50.0, 100.25, np.nan, 250.0],
            "merchant": ["Walmart", "Amazon", "Starbucks", "Target", "Walmart"],
            "mcc": [5411, 5812, 5812, 5411, 5999],
            "is_fraud": [0, 0, 1, 0, 0],
        }
        self.df = pd.DataFrame(data)
        self.tokenizer = DelimitedTabularTokenizer(num_bins=8)
        self.tokenizer.fit_schema(self.df)

    def test_special_tokens_initialization(self):
        self.assertEqual(self.tokenizer.pad_id, 0)
        self.assertEqual(self.tokenizer.bos_id, 1)
        self.assertEqual(self.tokenizer.eos_id, 2)
        self.assertEqual(self.tokenizer.unk_id, 3)
        self.assertEqual(self.tokenizer.eof_id, 4)
        self.assertEqual(self.tokenizer.eot_id, 5)

    def test_encode_full_row(self):
        row = {"amount": 50.0, "merchant": "Amazon", "mcc": 5812, "is_fraud": 0}
        token_ids = self.tokenizer.encode_row(row)
        tokens = self.tokenizer.decode_tokens(token_ids)

        # 4 fields * 3 tokens (field, val, eof) + 1 eot = 13 tokens
        self.assertEqual(len(token_ids), 13)
        self.assertEqual(tokens[-1], "<EOT>")
        self.assertEqual(tokens[2], "<EOF>")
        self.assertEqual(tokens[5], "<EOF>")
        self.assertEqual(tokens[8], "<EOF>")
        self.assertEqual(tokens[11], "<EOF>")

    def test_missing_field_dynamic_omission(self):
        # Row with missing 'amount' and missing 'merchant'
        row = {"amount": np.nan, "merchant": None, "mcc": 5411, "is_fraud": 0}
        token_ids = self.tokenizer.encode_row(row, omit_missing=True)
        tokens = self.tokenizer.decode_tokens(token_ids)

        # 2 present fields * 3 + 1 eot = 7 tokens
        self.assertEqual(len(token_ids), 7)
        self.assertNotIn("<FIELD_AMOUNT>", tokens)
        self.assertNotIn("<FIELD_MERCHANT>", tokens)
        self.assertEqual(tokens[-1], "<EOT>")

    def test_sequence_packing(self):
        rows = [
            {"amount": 10.5, "merchant": "Walmart", "mcc": 5411, "is_fraud": 0},
            {"amount": 50.0, "merchant": "Amazon", "mcc": 5812, "is_fraud": 0},
        ]
        packed = self.tokenizer.pack_sequences(rows, seq_length=32)

        input_ids = packed["input_ids"]
        labels = packed["labels"]
        mask = packed["attention_mask"]

        self.assertEqual(len(input_ids), 32)
        self.assertEqual(len(labels), 32)
        self.assertEqual(input_ids[0], self.tokenizer.bos_id)

        # Valid tokens: 1 BOS + 13 + 13 = 27 tokens
        self.assertEqual(sum(mask), 27)
        # Positions 27..31 are padded
        self.assertEqual(input_ids[27], self.tokenizer.pad_id)
        self.assertEqual(labels[27], -100)


if __name__ == "__main__":
    print("Running DelimitedTabularTokenizer Unit Tests...")
    unittest.main()

