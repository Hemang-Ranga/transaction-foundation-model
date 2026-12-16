# CLAUDE.md — Project Context for Claude Code

This repository contains **Hemang Ranga's M.Tech Thesis** building on NVIDIA's Transaction Foundation Model (TFM) toward a **schema-agnostic Native Tabular Foundation Model** using variable-length delimited bipartite serialization (`<BOS> <FIELD_1> VALUE_1 <EOF> ... <EOT>`).

## First Files to Read
1. **`AGENT_HANDOFF.md`** — Complete thesis story, recovered server inventory, detailed code audit of `master_pipeline.py` / `03_delimited_tokenizer.py`, and prioritized roadmap for improvements on a new GPU server.
2. **`experiments/EXPERIMENT_LOG.md`** — Complete log of Experiments 0–5, including recovered H200 metrics and audit caveats.
3. **`THESIS_BASELINE_ANALYSIS.md`** — Architectural breakdown, literature review, research directions, and Section 9 status.

## Current Repository Status (Recovered & Consolidated, Dec 2026)
All scripts, harvested datasets, and trained weights from the previous H200 server (`gilhost1`) have been **recovered and merged** into this repository:
- **Code in git**: `experiments/01_prototype.py` .. `04_multischema_smoke_test.py`, `scripts/harvest_datasets.py`, `scripts/inspect_environment.py`, `scripts/master_pipeline.py`, baseline notebooks (`01_*`–`05_*`), `src/`.
- **Data & Models locally present (git-ignored via `.gitignore`)**:
  - `data_harvested/` (~179 MB: 105 Parquet tables + `manifest.json`)
  - `data_ieee/` (~71 MB: `temporal_split/train.parquet` & `test.parquet`)
  - `models/tabular_foundation_model.pt` (~13.1 MB, `3,269,206` params, `vocab_size=2134`, `d_model=256`, `max_seq_len=256`)
  - `models/decoder-foundation-model/` (~58 MB baseline NVIDIA safetensors checkpoint)

## Critical Audit Findings: What Must Be Fixed Before Scaling Up
Inspecting the recovered `scripts/master_pipeline.py` and `experiments/03_delimited_tokenizer.py` revealed **five concrete issues** you should fix first on the new GPU server:
1. **Unseen-Field Zero-Shot Bug in `DelimitedTabularTokenizer.encode_row()`**: `encode_row` iterates over `self.schema.items()` (training columns) rather than `row`'s keys, and `fit_schema` stores unprefixed lowercase keys while overwriting collisions. Unseen or differently-cased IEEE-CIS columns (e.g., `'Amount'`, `'Merchant Name'`, `'MCC'`) are silently skipped instead of encoded with `<FIELD_UNK>` + numeric/value fallback!
2. **Tokenizer Not Saved With Checkpoint**: `models/tabular_foundation_model.pt` saves only `model.state_dict()`, without the fitted `DelimitedTabularTokenizer` vocabulary/bin edges. Always save tokenizer config/vocab alongside weights.
3. **Corpus Skew & Missing Anchors**: In `data_harvested/manifest.json`, **78 of 105 tables are OpenML Forex bar streams**, while `anchor_paysim.parquet` and `anchor_tabformer.parquet` failed silently in `try/except` and are missing. Also, pretraining only sampled `200` rows per table (`21,000` rows = `2,625` sequences) and randomly shuffled rows, destroying per-user transaction history.
4. **Raw Baseline Sanity (`0.4931` ROC-AUC)**: In `master_pipeline.py`, `evaluate_downstream_xgboost` subsampled `10k/5k` rows, includes a silent fallback (`y_test[:3%] = 1` if `<2` classes), and produced a near-random `0.4931` raw ROC-AUC. Audit `data_ieee/temporal_split/*.parquet` and align evaluation with `01_ieee_dataset_baseline.py` first.
5. **Hardcoded GPU Index**: `experiments/03_*`, `04_*`, `scripts/harvest_datasets.py`, `inspect_environment.py`, and `master_pipeline.py` hardcode `os.environ["CUDA_VISIBLE_DEVICES"] = "5"`. Replace with CLI arg / env-var fallback on any new server.

## Non-Negotiable Technical & Scientific Rules
1. **Standard Causal Attention Only** during next-token prediction (no intra-transaction bidirectional masking with CLM).
2. **Explicit Delimited Pairing**: `<BOS> <FIELD_i> VALUE_i <EOF> ... <EOT>`; omit missing fields rather than injecting padding tokens.
3. **Strict Benchmark Isolation**: Keep IEEE-CIS excluded from multi-table pretraining for zero-shot transfer; preserve chronological temporal splits.
4. **Never Delete Existing Files Without Asking**: Preserve baseline notebooks and scripts; put improved versions in cleanly named new modules or clearly tracked updates.
