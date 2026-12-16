#!/usr/bin/env python3
"""
Multi-Schema Batching Smoke Test for Native Tabular Foundation Models
Author: Hemang Ranga (M.Tech Thesis)
Experiment 4: Multi-Schema Pretraining & Delimited Boundary Condition Test

Tests pretraining a Causal Transformer Decoder across 5 heterogeneous financial
tables with variable columns and schemas using DelimitedTabularTokenizer.
Verifies that:
1. Masked Cross-Entropy Loss converges across mixed heterogeneous sequences.
2. The model learns explicit field boundaries (<EOF>) after values.
3. The model learns explicit transaction boundaries (<EOT>) across disparate schemas.
"""

import os
import sys
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Strict GPU server safety: Allocate only GPU 5
os.environ["CUDA_VISIBLE_DEVICES"] = "5"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

# Import DelimitedTabularTokenizer
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.append(str(CURRENT_DIR))
from importlib import import_module
delimited_mod = import_module("03_delimited_tokenizer")
DelimitedTabularTokenizer = delimited_mod.DelimitedTabularTokenizer


class TabularCausalTransformer(nn.Module):
    """
    Causal Transformer Decoder for Native Tabular Foundation Modeling.
    Operates over variable-length bipartite sequences with <EOF> and <EOT> delimiters.
    """
    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4, num_layers: int = 3, dim_feedforward: int = 256, max_seq_len: int = 512):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        batch_size, seq_len = input_ids.size()
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        
        # Causal attention mask: upper triangular is -inf
        causal_mask = torch.triu(torch.full((seq_len, seq_len), float('-inf'), device=input_ids.device), diagonal=1)
        
        # Padding key mask: True for positions that should be ignored in attention
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None

        x = self.embedding(input_ids) + self.pos_embedding(positions)
        h = self.transformer(x, mask=causal_mask, src_key_padding_mask=key_padding_mask, is_causal=True)
        h = self.norm(h)
        logits = self.lm_head(h)
        return logits


def load_five_diverse_datasets(data_dir: Path) -> List[Tuple[str, pd.DataFrame]]:
    """Select 5 diverse datasets with variable column counts and distinct schemas."""
    # Desired diverse candidates
    candidates = [
        ("openml_insurance_charges.parquet", "Insurance Charges"),
        ("openml_credit_approval.parquet", "Credit Approval"),
        ("openml_bank_marketing.parquet", "Bank Marketing"),
        ("openml_credit_g.parquet", "German Credit"),
        ("openml_credit_card_fraud.parquet", "Credit Card Fraud"),
        ("openml_default_of_credit_card_clients.parquet", "Default Credit Clients"),
        ("openml_heloc.parquet", "HELOC Risk"),
    ]

    loaded = []
    for filename, display_name in candidates:
        filepath = data_dir / filename
        if filepath.exists():
            try:
                df = pd.read_parquet(filepath)
                loaded.append((display_name, df))
                print(f"[Loaded Dataset] {display_name:<25} | File: {filename:<35} | Shape: {df.shape}")
                if len(loaded) == 5:
                    break
            except Exception as e:
                print(f"Error loading {filepath}: {e}")

    if len(loaded) < 5:
        # Fallback: take any 5 parquet files available
        all_parquets = list(data_dir.glob("*.parquet"))
        for p in all_parquets:
            if p.name not in [c[0] for c in candidates]:
                df = pd.read_parquet(p)
                loaded.append((p.stem, df))
                print(f"[Fallback Loaded] {p.stem:<25} | Shape: {df.shape}")
                if len(loaded) == 5:
                    break

    assert len(loaded) >= 5, f"Expected 5 datasets, but only found {len(loaded)}"
    return loaded


def run_multischema_smoke_test():
    print("=" * 80)
    print("EXPERIMENT 4: MULTI-SCHEMA BATCHING SMOKE TEST")
    print("=" * 80)

    # 1. Verify CUDA device
    assert torch.cuda.is_available(), "CUDA is not available!"
    device = torch.device("cuda:0") # Refers to CUDA_VISIBLE_DEVICES=5
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Executing on GPU: {gpu_name} (Strict CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")

    # 2. Load 5 heterogeneous datasets
    data_dir = PROJECT_ROOT / "data_harvested"
    datasets = load_five_diverse_datasets(data_dir)
    print("\nSelected 5 Heterogeneous Schemas for Pretraining:")
    for i, (name, df) in enumerate(datasets, 1):
        print(f"  {i}. {name:<25} -> {len(df.columns)} columns, {len(df)} rows")

    # 3. Fit unified DelimitedTabularTokenizer across all 5 schemas
    print("\nFitting DelimitedTabularTokenizer across all 5 schemas...")
    tokenizer = DelimitedTabularTokenizer(num_bins=16, max_cats_per_col=100)
    for name, df in datasets:
        tokenizer.fit_schema(df)

    vocab_size = tokenizer.vocab_size
    print(f"Unified Vocabulary Size: {vocab_size}")
    print(f"Special Tokens: <PAD>={tokenizer.pad_id}, <BOS>={tokenizer.bos_id}, <EOF>={tokenizer.eof_id}, <EOT>={tokenizer.eot_id}")
    print(f"Total Unique Fields in Unified Schema: {len(tokenizer.schema)}")

    # 4. Multi-Schema Row Sampling and Sequence Packing
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    rows_per_dataset = 120
    all_multi_schema_rows = []
    
    # Track which dataset each row came from for evaluation
    row_dataset_labels = []
    for ds_idx, (name, df) in enumerate(datasets):
        sample_df = df.sample(n=min(rows_per_dataset, len(df)), random_state=42 + ds_idx)
        for _, row in sample_df.iterrows():
            all_multi_schema_rows.append(row.to_dict())
            row_dataset_labels.append(name)

    # Shuffle rows across datasets to form interleaved multi-schema stream
    combined = list(zip(all_multi_schema_rows, row_dataset_labels))
    random.shuffle(combined)
    all_multi_schema_rows, row_dataset_labels = zip(*combined)
    all_multi_schema_rows = list(all_multi_schema_rows)

    seq_length = 128
    packed_sequences = []
    chunk_size = 6  # pack groups of rows into seq_length
    for i in range(0, len(all_multi_schema_rows), chunk_size):
        chunk = all_multi_schema_rows[i:i + chunk_size]
        packed = tokenizer.pack_sequences(chunk, seq_length=seq_length)
        packed_sequences.append(packed)

    print(f"\nGenerated {len(packed_sequences)} packed multi-schema sequences (seq_len={seq_length}).")

    # Inspect a decoded sample sequence
    sample_seq = packed_sequences[0]["input_ids"]
    decoded_sample = tokenizer.decode_tokens(sample_seq[:45])
    print(f"Sample Interleaved Sequence Prefix (first 45 tokens):\n{' '.join(decoded_sample)} ...\n")

    # Build PyTorch Tensors & DataLoader
    input_ids_tensor = torch.tensor([s["input_ids"] for s in packed_sequences], dtype=torch.long)
    labels_tensor = torch.tensor([s["labels"] for s in packed_sequences], dtype=torch.long)
    mask_tensor = torch.tensor([s["attention_mask"] for s in packed_sequences], dtype=torch.long)

    dataset_tensor = torch.utils.data.TensorDataset(input_ids_tensor, labels_tensor, mask_tensor)
    batch_size = 16
    loader = torch.utils.data.DataLoader(dataset_tensor, batch_size=batch_size, shuffle=True)

    # 5. Initialize Model & Optimizer
    model = TabularCausalTransformer(
        vocab_size=vocab_size,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=256,
        max_seq_len=seq_length
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Tabular Causal Transformer Initialized: {total_params:,} parameters on {device}.")

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)

    # 6. Training Loop
    epochs = 40
    print(f"\nStarting Pretraining across Heterogeneous Schemas ({epochs} Epochs)...")
    loss_history = []
    
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        batches = 0
        for b_input, b_labels, b_mask in loader:
            b_input = b_input.to(device)
            b_labels = b_labels.to(device)
            b_mask = b_mask.to(device)

            optimizer.zero_grad()
            logits = model(b_input, attention_mask=b_mask)
            loss = criterion(logits.view(-1, vocab_size), b_labels.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        avg_loss = epoch_loss / batches
        loss_history.append(avg_loss)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"  Epoch [{epoch:02d}/{epochs:02d}] - Masked Cross-Entropy Loss: {avg_loss:.4f}")

    initial_loss = loss_history[0]
    final_loss = loss_history[-1]
    print(f"\nLoss Progression: Initial Loss = {initial_loss:.4f} -> Final Loss = {final_loss:.4f}")
    assert final_loss < initial_loss * 0.5, f"Loss did not decrease sufficiently: {initial_loss:.4f} -> {final_loss:.4f}"
    print("[PASS] Cross-Entropy Loss successfully converged on multi-schema sequences!")

    # 7. Boundary Prediction Verification Tests
    print("\n" + "=" * 80)
    print("BOUNDARY CONDITION & DELIMITER PREDICTION VERIFICATION")
    print("=" * 80)

    model.eval()
    with torch.no_grad():
        # --- TEST A: End of Field (<EOF>) Prediction ---
        print("\nTest A: Verifying <EOF> prediction after Field-Value pairs across schemas...")
        eof_correct = 0
        eof_total = 0

        for ds_name, df in datasets:
            sample_row = df.dropna().iloc[0].to_dict()
            # Encode single row
            row_tokens = tokenizer.encode_row(sample_row)
            # Find all positions where a field value occurred: [field_id, val_id, eof_id]
            for idx in range(1, len(row_tokens) - 1, 3):
                # Prompt consists of BOS + tokens up to val_id
                prefix = [tokenizer.bos_id] + row_tokens[:idx + 1]
                inp = torch.tensor([prefix], dtype=torch.long, device=device)
                logits = model(inp)
                pred_token_id = torch.argmax(logits[0, -1, :]).item()
                pred_token = tokenizer.id_to_token.get(pred_token_id, f"<ID_{pred_token_id}>")
                
                if pred_token_id == tokenizer.eof_id:
                    eof_correct += 1
                eof_total += 1

        eof_acc = (eof_correct / eof_total) * 100.0 if eof_total > 0 else 0.0
        print(f"  <EOF> Prediction Accuracy: {eof_correct}/{eof_total} ({eof_acc:.1f}%)")
        assert eof_acc >= 75.0, f"<EOF> accuracy too low ({eof_acc:.1f}%)"
        print(f"  [PASS] Model learned to emit <EOF> immediately after values across heterogeneous schemas!")

        # --- TEST B: End of Transaction (<EOT>) Prediction ---
        print("\nTest B: Verifying <EOT> prediction at transaction boundaries...")
        eot_top3_hits = 0
        eot_total = 0

        for ds_name, df in datasets:
            # Test multiple rows per dataset
            for r_idx in range(min(5, len(df))):
                row_dict = df.dropna().iloc[r_idx].to_dict()
                row_tokens = tokenizer.encode_row(row_dict)
                # Prefix up to the final <EOF> right before <EOT>
                prefix = [tokenizer.bos_id] + row_tokens[:-1]
                inp = torch.tensor([prefix], dtype=torch.long, device=device)
                logits = model(inp)
                topk_preds = torch.topk(logits[0, -1, :], k=3).indices.tolist()
                topk_tokens = [tokenizer.id_to_token.get(tid, f"<ID_{tid}>") for tid in topk_preds]

                if tokenizer.eot_id in topk_preds:
                    eot_top3_hits += 1
                eot_total += 1

        eot_top3_rate = (eot_top3_hits / eot_total) * 100.0
        print(f"  <EOT> Top-3 Boundary Accuracy: {eot_top3_hits}/{eot_total} ({eot_top3_rate:.1f}%)")
        assert eot_top3_rate >= 70.0, f"<EOT> boundary rate too low ({eot_top3_rate:.1f}%)"
        print(f"  [PASS] Model learned transaction boundaries (<EOT>) across variable column lengths!")

    print("\n" + "=" * 80)
    print("ALL EXPERIMENT 4 SMOKE TEST CHECKS PASSED SUCCESSFULLY!")
    print("=" * 80)

    return {
        "gpu_name": gpu_name,
        "vocab_size": vocab_size,
        "datasets": [name for name, _ in datasets],
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "eof_accuracy": eof_acc,
        "eot_top3_rate": eot_top3_rate,
    }


if __name__ == "__main__":
    results = run_multischema_smoke_test()

