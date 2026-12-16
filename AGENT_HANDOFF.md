# AGENT_HANDOFF: Transaction Foundation Model (M.Tech Thesis)

> **Audience**: Claude Code and any AI Agent / Researcher picking up work on a new GPU Server.  
> **Repository**: [https://github.com/Hemang-Ranga/transaction-foundation-model](https://github.com/Hemang-Ranga/transaction-foundation-model)  
> **Branch**: `main`  
> **Author**: Hemang Ranga (hemangranga@gmail.com)  
> **Thesis Topic**: Towards a Native Tabular Foundation Model: Variable-Length Field–Value Serialization and Boundary-Conditioned Representations for Financial Transactions.  
> **Last Updated**: December 2026 (Recovered from `gilhost1` backup and audited)

---

> [!IMPORTANT]
> **Stage-2 update (16 Dec 2026) — read `THESIS_STAGE2_REPORT.md` first.** The V1 Experiment-5 result described below
> has been **retracted** (evaluation table was the ULB credit-card table, not IEEE-CIS; all labels were zero and
> replaced by fabricated positives; the table was also in the pretraining corpus). All issues listed in Section 4 are
> addressed by the new `tfm2/` pipeline, evaluated on raw IEEE-CIS. This file is kept as the Stage-1/V1 record.

## 0. Current Status: Recovered from Server Backup & Ready for V2 Improvements

> [!NOTE]
> **Recovery Completed (December 2026)**:
> All scripts, harvested datasets, and trained weights created on the previous lab GPU server (`gilhost1`, 8× NVIDIA H200, GPU 5) have been **recovered from `D:\TFM_Backup\transaction-foundation-model` and merged cleanly into this repository**.
> - **All Python scripts** (`03_delimited_tokenizer.py`, `04_multischema_smoke_test.py`, `harvest_datasets.py`, `inspect_environment.py`, `master_pipeline.py`) are now present in this repo for git tracking.
> - **All data & checkpoints** (`data_harvested/`, `data_ieee/`, `models/tabular_foundation_model.pt`, `models/decoder-foundation-model/`) are present locally and ignored via `.gitignore`.
> - **Next Goal with Claude Code**: Fix the concrete bugs discovered during our code audit of the V1 prototype (Section 4), strengthen the corpus and tokenizer, and scale pretraining & evaluation on a new GPU server.

---

## 1. Executive Summary & Thesis Objective

This repository builds upon NVIDIA's **Transaction Foundation Model (TFM)** blueprint. The goal of this M.Tech thesis is to transition transaction foundation models from rigid, dataset-specific, fixed-schema sequences into **schema-agnostic, variable-length tabular foundation models** capable of general financial representation learning and cross-dataset transfer.

### The Core Problem with the Baseline (`src/tokenizer/financial_pipeline.py`)
- Every transaction is forced into a fixed sequence of **12 fields**: `[User, Card, Year, Month, Day, Time, Amount, Use, Merchant, City, State, Zip]`.
- Field identity is positional or fused into the value token (e.g., `AMT_4`).
- Missing values require imputation or dummy tokens; arbitrary column counts (5 vs. 16 vs. 30+) cannot be handled.
- Downstream embedding extraction (`src/decoder_inference.py`) slices the arbitrary last non-padding token of the fixed sequence.

### Our Research Formulation: Delimited Bipartite Serialization (`<EOF>` & `<EOT>`)
Each transaction is serialized as a variable-length sequence of explicit field–value pairs with field-level (`<EOF>`) and transaction-level (`<EOT>`) boundaries:
```text
<BOS> <FIELD_1> VALUE_1 <EOF> <FIELD_2> VALUE_2 <EOF> ... <FIELD_K> VALUE_K <EOT>
```
1. **Field Identity Travels With Value**: `[<FIELD_AMOUNT>, <BIN_12>, <EOF>, <FIELD_MERCHANT>, <CAT_WALMART>, <EOF>, <EOT>]`.
2. **Dynamic Length & Missing-Field Omission**: Null/missing fields are omitted without intra-transaction zero-padding.
3. **Standard Causal Attention**: Next-token prediction without intra-transaction bidirectional leakage.
4. **`<EOT>` Pooling Hypothesis**: Under causal attention, `<EOT>` attends to all preceding field–value tokens in the transaction, making its hidden state a natural transaction embedding candidate (to be compared empirically against last-token and mean pooling).

---

## 2. Full Chronological Story & Verified Results

### Phase 1: Baseline Reproduction & IEEE-CIS Adaptation (In Repo)
- Reproduced NVIDIA's 29M-parameter Llama decoder-only TFM pipeline on **TabFormer** (`01_dataset_baseline.ipynb` – `05_xgboost_fraud_detection.ipynb`).
- Adapted TFM to **IEEE-CIS** (`01_ieee_dataset_baseline.ipynb`/`.py` – `05_ieee_*`): engineered proxy `User` and `Card` IDs, mapped columns to the 12-field schema, built chronological temporal splits (`data_ieee/temporal_split/`), extracted 512d last-token embeddings, applied 64d PCA compression, and evaluated XGBoost (**+14.5% AP lift** over raw XGBoost when combining embeddings + raw features).
- Delivered **Stage 1 Thesis Presentation** (`CS25MTECH14005_Hemang_Stage1 (1).pptx`) and authored [`THESIS_BASELINE_ANALYSIS.md`](THESIS_BASELINE_ANALYSIS.md).

### Phase 2: Architectural Audit & Local Prototype (In Repo)
- **Experiment 0 (`experiments/EXPERIMENT_LOG.md`)**: Audited `src/tokenizer/financial_pipeline.py` and confirmed baseline checkpoints cannot be reused for variable-length serialization.
- **Experiment 1 (`experiments/01_prototype.py`)**: Implemented `BipartiteTokenizer` (`<FIELD> VALUE ... <EOT>`), dynamic missing-field omission, and `-100` label masking; 3 unit tests passed.
- **Experiment 2 (`experiments/02_smoke_test.py`)**: Trained 2-layer `TinyCausalModel` on synthetic transactions; loss converged `2.9594 -> 0.4910` locally (`3.1802 -> 0.4862` on `gilhost1`).

### Phase 3: Delimited Tokenizer, Multi-Schema Batching & H200 Pretraining (Recovered from `gilhost1`)
1. **Experiment 3 — Delimited Tabular Tokenizer (`experiments/03_delimited_tokenizer.py`)**:
   - Implemented `DelimitedTabularTokenizer` with special tokens `<PAD>=0, <BOS>=1, <EOS>=2, <UNK>=3, <EOF>=4, <EOT>=5, <FIELD_UNK>=6`, global quantile bins `<BIN_0>..`, categorical vocab `<CAT_*>`, and missing-field omission; 4 unit tests passed in `0.003s`.
2. **Experiment 4 — Multi-Schema Smoke Test (`experiments/04_multischema_smoke_test.py`)**:
   - Trained a 3-layer `TabularCausalTransformer` (`d_model=128`, 4 heads) across 5 tables (`Insurance Charges` 11 cols, `Credit Approval` 16 cols, `Bank Marketing` 17 cols, `German Credit` 21 cols, `Credit Card Fraud` 30 cols; unified vocab = `285` across `76` fields).
   - Loss converged `4.1011 -> 0.1293` (40 epochs on H200 GPU 5); achieved `100.0%` (`93/93`) `<EOF>` prediction accuracy and `100.0%` (`25/25`) Top-3 `<EOT>` accuracy.
3. **Experiment 5 — 105-Table Pretraining & Zero-Shot IEEE-CIS Evaluation (`scripts/master_pipeline.py`, `models/tabular_foundation_model.pt`)**:
   - **Corpus (`data_harvested/manifest.json`)**: `105` Parquet tables (`94` OpenML, `11` HuggingFace), `3,102,256` total rows (up to `50,000` rows/table), `6` to `34` columns; IEEE-CIS excluded.
   - **Checkpoint (`models/tabular_foundation_model.pt`)**: Inspected directly on disk — `4`-layer `TabularCausalTransformer`, `d_model=256`, `8` heads, `dim_feedforward=512`, `max_seq_len=256`, `vocab_size=2134`, **`3,269,206` total parameters (~3.27M)**. *(Reported as "1.2M" in earlier terminal summary, which excluded embeddings/head).*
   - **Training**: 5,000 steps on H200 GPU 5 (`torch.bfloat16`, batch size `128`, AdamW `lr=1.5e-3`) at `76.3 steps/s`; loss `7.9633 -> 0.1441` (1k) `-> 0.0684` (3k) `-> 0.0589` (5k).
   - **Reported Zero-Shot IEEE-CIS XGBoost Metrics**:
     - Raw Features Baseline: `ROC-AUC = 0.4931` | `PR-AUC = 0.0300`
     - Learned `<EOT>` Embeddings Alone: `ROC-AUC = 0.4922` | `PR-AUC = 0.0291`
     - Combined (Raw + `<EOT>`): `ROC-AUC = 0.5345` | `PR-AUC = 0.0347`

---

## 3. Repository Map (Verified On Disk)

```text
transaction-foundation-model/
├── CLAUDE.md                         <-- Auto-loaded brief for Claude Code
├── AGENT_HANDOFF.md                  <-- [THIS FILE] Full thesis story, audit & roadmap
├── THESIS_BASELINE_ANALYSIS.md       <-- Architectural critique, 5 directions & Section 9 status
├── CS25MTECH14005_Hemang_Stage1 (1).pptx <-- Stage 1 defense slides
├── .gitignore                        <-- Ignores data/, data_ieee/, data_harvested/, models/
│
├── experiments/
│   ├── EXPERIMENT_LOG.md             <-- Log of Experiments 0–5 + audit notes
│   ├── 01_prototype.py               <-- BipartiteTokenizer + 3 unit tests
│   ├── 02_smoke_test.py              <-- TinyCausalModel synthetic smoke test
│   ├── 03_delimited_tokenizer.py     <-- DelimitedTabularTokenizer (<EOF> & <EOT>)
│   └── 04_multischema_smoke_test.py  <-- 5-dataset multi-schema boundary test
│
├── scripts/
│   ├── harvest_datasets.py           <-- OpenML + HF harvester (initial 46-table script)
│   ├── inspect_environment.py        <-- Directory/disk inspection helper
│   ├── master_pipeline.py            <-- End-to-end 105-table pretrain + IEEE-CIS eval
│   └── train_decoder_model.py        <-- Baseline NeMo AutoModel script
│
├── data_harvested/                   <-- [GIT-IGNORED, 179 MB] 105 Parquet tables + manifest.json
├── data_ieee/                        <-- [GIT-IGNORED, 71 MB] temporal_split/{train,test}.parquet
├── models/
│   ├── decoder-foundation-model/     <-- [GIT-IGNORED, 58 MB] NVIDIA baseline safetensors
│   └── tabular_foundation_model.pt   <-- [GIT-IGNORED, 13.1 MB] Recovered 3.27M state_dict
│
├── 01_dataset_baseline.ipynb ... 05_xgboost_fraud_detection.ipynb  <-- Baseline & IEEE notebooks
└── src/                              <-- Baseline tokenizer, CLM data, inference modules
```

---

## 4. Deep Code Audit: Flaws Found in V1 & What to Improve Next (For Claude Code)

A line-by-line review of `experiments/03_delimited_tokenizer.py`, `scripts/master_pipeline.py`, and `data_harvested/manifest.json` revealed **6 high-priority engineering & scientific issues** to address on the next GPU server:

### Issue 1: Unseen-Schema Tokenization Bug (`03_delimited_tokenizer.py` & `master_pipeline.py`)
- `fit_schema(df, dataset_name=...)` registers prefixed field tokens like `<FIELD_OPENML_CREDIT_AMOUNT>`, **but stores `self.schema[col]` keyed only by unprefixed `col`**, silently overwriting colliding column names across datasets.
- Worse, `encode_row(row)` iterates `for col, col_info in self.schema.items():` instead of iterating over `row`'s actual columns. When evaluating **unseen IEEE-CIS** (`data_ieee/temporal_split/` has Title Case columns like `'Amount'`, `'Merchant Name'`, `'MCC'`, `'Zip'`, `'Use Chip'`, whereas pretraining tables were lowercased by `clean_col`), unseen or differently-cased columns are **completely skipped** instead of emitting `<FIELD_UNK>` + quantized/hashed value tokens!
- Furthermore, `extract_eot_embeddings()` in `master_pipeline.py` did not prepend `<BOS>` before `[encode_row(r)]`, creating a train/inference distribution mismatch (`pack_sequences` always starts with `<BOS>`).
- **Fix for V2**: Refactor `encode_row` to iterate over the incoming row's fields, normalize column names consistently, handle truly unseen fields via `<FIELD_UNK>` (or semantic/textual field embeddings / subword field tokens instead of closed per-column IDs!), and compute numeric bins cleanly for unseen numeric columns (e.g., per-column z-score / log-magnitude quantile bins rather than training-table lookup).

### Issue 2: Tokenizer State Was Not Saved Alongside Weights
- `models/tabular_foundation_model.pt` stores only `model.state_dict()` (`vocab_size=2134`). The `DelimitedTabularTokenizer` object (`token_to_id`, `schema`, `bin_edges`) was **never saved** (`json` or `pickle`). Thus the checkpoint cannot reliably be loaded for standalone inference unless the exact `manifest.json` fitting loop is re-run deterministically.
- **Fix for V2**: Save `{ "model_state_dict": ..., "tokenizer_config": ..., "model_config": ... }` (or a `tokenizer.json` alongside `.pt`).

### Issue 3: Severe Corpus Skew & Missing Transaction Anchors
- Inspecting `data_harvested/manifest.json` shows **78 of 105 tables are OpenML Forex OHLC bar streams** (`59` `openml_forex_stream_41727..41787` + `19` other `openml_forex_*` tables), leaving only **~27 true banking/credit/fraud/insurance tables**.
- Both **`anchor_paysim.parquet`** and **`anchor_tabformer.parquet`** are **missing** from `data_harvested/` (their downloads failed silently inside `try/except` blocks in `master_pipeline.py`).
- **Fix for V2**: Replace redundant forex price bars with genuinely diverse **event/transaction tables** (PaySim, TabFormer, e-commerce clickstream/orders, retail/POS receipts, banking transfers, credit/loan events) and **stratify sampling across tables** instead of letting 78 forex tables dominate 74% of batches.

### Issue 4: Tiny Effective Training Data & Loss of Temporal User Sequences
- `pretrain_foundation_model` in `master_pipeline.py` sampled only **`200` rows per table** (`21,000` rows total -> `2,625` packed sequences), then looped over those exact `2,625` sequences for 5,000 steps (~244 epochs of memorization -> loss `0.0589`).
- It also called `random.shuffle(all_rows)` globally, destroying user/card chronological sequences and forcing `seq_len=256`.
- **Fix for V2**: Stream/sample **millions of rows** (not `200/table`), preserve **chronological multi-transaction sequences per user/account** where user IDs exist (`User` / `Card` / `account_id`) while packing heterogeneous standalone rows elsewhere, and increase `max_seq_len` to `512–2048`.

### Issue 5: Raw Baseline Anomaly (`0.4931` ROC-AUC) Must Be Audited First
- In `master_pipeline.py`, `evaluate_downstream_xgboost()` got **`0.4931` ROC-AUC** on Raw Features Baseline (basically random guessing on IEEE-CIS, whereas `01_ieee_dataset_baseline.py` on full temporal splits produces a real predictive baseline).
- Potential causes visible in `master_pipeline.py`: subsampling only `10,000` train / `5,000` test rows, keeping raw string proxy IDs `'User'`/`'Card'` with `OrdinalEncoder`, default shallow XGBoost without class-imbalance handling (`scale_pos_weight`) or `aucpr` early stopping, and the fallback `if len(np.unique(y)) < 2: y[:3%] = 1`.
- **Fix for V2**: First verify `data_ieee/temporal_split/{train,val,test}.parquet` directly against `01_ieee_dataset_baseline.py` so the Raw Baseline XGBoost benchmark is realistic and competitive before measuring any embedding lift!

### Issue 6: Hardcoded `CUDA_VISIBLE_DEVICES = "5"` & Architecture Improvements
- `experiments/03_*`, `04_*`, and `scripts/*.py` hardcode `os.environ["CUDA_VISIBLE_DEVICES"] = "5"`. Make GPU selection an argument/environment variable on the new server.
- **Architectural Next Steps (Research Frontiers for Claude Code)**:
  1. **True Open-Schema Field Representation**: Replace closed `<FIELD_DATASET_COL>` tokens (which cannot generalize zero-shot to unseen column names!) with **subword/BPE field-name tokenization** or **pretrained text embeddings of column names** (e.g., `TransactionAmt`, `card1`, `P_emaildomain`), so a model pretrained on `"amount"` / `"merchant"` automatically transfers semantically to `"TransactionAmt"` / `"card1"`.
  2. **Magnitude-Preserving Numeric Encoding**: Replace per-column quantile bins (which require knowing test quantiles!) with **global log-scale / scientific-notation / digit tokenization** or **continuous numeric projection heads (xVal / Fourier features)** for zero-shot numeric transfer.
  3. **Scale Capacity & Context**: Scale from the `3.27M` (`256d`, 4-layer) prototype up to **`29M`–`100M+` parameters** using Llama/RoPE + RMSNorm + SwiGLU (matching NVIDIA's modern decoder backbone rather than `nn.TransformerEncoder` with learned `pos_embedding`).
  4. **Rigorous Controlled Experiments**:
     - `<EOT>` pooling vs. last-token pooling vs. mean pooling.
     - Full-dim embeddings vs. 64d PCA ablation.
     - Canonical vs. randomized field ordering (Level 2 order invariance).
     - Missing-field dropout stress tests and multi-dataset zero-shot transfer beyond IEEE-CIS (e.g., TabFormer, Credit Card Fraud, PaySim).

---

## 5. Critical Rules for Claude Code
1. **Never delete existing files without asking the user first.**
2. **Preserve Causal Attention** during next-token prediction.
3. **Keep IEEE-CIS strictly excluded** from pretraining when claiming zero-shot transfer; preserve chronological temporal splits.
4. **Always save tokenizer artifacts alongside model checkpoints** and record exact hyperparameters, sample counts, seeds, and honest baselines in `experiments/EXPERIMENT_LOG.md`.
5. **Commit scripts and updated `.md` logs to git regularly**, keeping large datasets (`data_harvested/`, `data_ieee/`, `data/`) and checkpoints (`models/`) git-ignored.
