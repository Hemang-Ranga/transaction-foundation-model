# Experiment Log

> **Repository Status (December 2026)**:
> All scripts, harvested datasets (`data_harvested/`), IEEE-CIS temporal splits (`data_ieee/`), and trained weights (`models/tabular_foundation_model.pt`) from the `gilhost1` H200 server have been **recovered from backup and merged into this repository**. See `AGENT_HANDOFF.md` (Section 4) for critical code-audit findings before scaling up Experiments 3–5 on a new GPU server.

---

## Experiment 0: Baseline Audit (In Repo)
**Hypothesis**: The existing baseline successfully loads data, tokenizes into a fixed 12-token grammar, and trains a Causal LM using standard next-token prediction, where embeddings are extracted via last-token pooling.
**Changed Component**: None.
**Unchanged Components**: All.
**Dataset & Schema**: IEEE-CIS mapped to TabFormer schema (12 strict fields).
**Result**: Verified by inspecting `src/tokenizer/financial_pipeline.py` (fixed 12 fields per transaction) and `src/decoder_inference.py` (last-token pooling).
**Interpretation**: The baseline works, but it strictly couples field identity to value (e.g. `AMT_4`), flattening transactions into rigid sequences without explicit boundaries, limiting schema robustness.
**Next Action**: Implement a variable-length bipartite serialization prototype to decouple field identity from values.

---

## Experiment 1: Variable-Length Serialization Prototype (In Repo)
**Hypothesis**: A tokenizer can reliably construct transactions as bipartite field-value pairs (`<FIELD>` `VALUE`) terminated by an `<EOT>` token, gracefully handling missing fields and producing valid input IDs and attention masks for causal language modeling.
**Changed Component**: `experiments/01_prototype.py` (`BipartiteTokenizer` and sequence packer).
**Unchanged Components**: Baseline pipeline untouched.
**Dataset & Schema**: Synthetic unit-test transactions (AMOUNT, MERCHANT, MCC).
**Status**: Completed and passed (3 unit tests passed). The tokenizer dynamically constructs variable-length sequences, handles missing fields without padding corruption, and generates valid shifted label sequences (`-100` on `<PAD>`) for causal LM.

---

## Experiment 2: Small Model-Training Smoke Test (In Repo)
**Hypothesis**: A causal Transformer model can successfully process the packed variable-length bipartite sequences, compute sensible masked cross-entropy loss, and learn to predict valid field/value tokens and transaction boundaries (`<EOT>`).
**Changed Component**: `experiments/02_smoke_test.py` (`TinyCausalModel`, 2-layer PyTorch Transformer).
**Unchanged Components**: `BipartiteTokenizer` from Exp 1.
**Dataset & Schema**: Synthetic subset (AMOUNT, MERCHANT, MCC; 500 rows, 30% missing MCC).
**Status**: Completed and passed.
**Result**: Loss converged from `2.9594` to `0.4910` locally (`3.1802` to `0.4862` on `gilhost1` conda env) over 50 epochs. Model predicted `<MCC>` after `['<BOS>', '<AMOUNT>', '10.0', '<MERCHANT>', 'AMAZON']`.
**Next Action**: Add explicit field delimiters (`<EOF>`) and test across real multi-schema financial datasets.

---

## Experiment 3: Delimited Tabular Tokenizer with Explicit `<EOF>` & `<EOT>` (Recovered in Repo)
**Component**: `experiments/03_delimited_tokenizer.py` (`DelimitedTabularTokenizer`).
**Server**: `gilhost1` (H200 env).
**Hypothesis**: Augmenting bipartite serialization with an explicit end-of-field delimiter (`<EOF>`) creates unambiguous field/value boundaries: `<BOS> <FIELD_1> VALUE_1 <EOF> <FIELD_2> VALUE_2 <EOF> ... <EOT>`.
**Recorded Result**:
- Special tokens: `<PAD>=0`, `<BOS>=1`, `<EOS>=2`, `<UNK>=3`, `<EOF>=4`, `<EOT>=5`, `<FIELD_UNK>=6`.
- Dynamic numerical quantile binning (`<BIN_0>` to `<BIN_{num_bins-1}>`) and categorical vocabulary mapping.
- Missing fields omitted without padding distortion; causal target shifting with `-100` pad masking.
- 4 unit tests passed in `0.003s`.
**Audit Note**: `fit_schema` registers prefixed field tokens when `dataset_name` is passed, while keying `self.schema[col]` by unprefixed column names, and `encode_row` iterates over `self.schema` rather than the incoming row's fields—meaning unseen column names are skipped instead of emitted with `<FIELD_UNK>`. Fix this in V2.

---

## Experiment 4: Multi-Schema Batching & Boundary Learning Smoke Test (Recovered in Repo)
**Component**: `experiments/04_multischema_smoke_test.py` (`TabularCausalTransformer`, 3 layers, `d_model=128`, 4 heads).
**Server**: `gilhost1` (NVIDIA H200, `CUDA_VISIBLE_DEVICES=5`).
**Hypothesis**: A single Causal Transformer Decoder can pretrain across packed variable-length sequences from 5 disjoint financial datasets with varying column counts and learn `<EOF>` and `<EOT>` boundaries.
**Dataset & Schema** (sampled from `data_harvested/`):
- Insurance Charges (11 columns, 23,548 rows)
- Credit Approval (16 columns, 690 rows)
- Bank Marketing (17 columns, 45,211 rows)
- German Credit (21 columns, 1,000 rows)
- Credit Card Fraud (30 columns, 50,000 rows)
**Recorded Results**:
- Unified vocabulary: `285` tokens across `76` unique schema fields (`120` sampled rows per dataset -> `100` packed sequences of `seq_len=128`).
- Masked Cross-Entropy loss converged from `4.1011` (Epoch 1) to `0.1293` (Epoch 40).
- `<EOF>` prediction accuracy after values: `100.0%` (`93/93`).
- `<EOT>` Top-3 prediction accuracy at transaction boundaries: `100.0%` (`25/25`).

---

## Experiment 5: 105-Table Foundation Pretraining & Zero-Shot IEEE-CIS Evaluation (Recovered in Repo — Audit Required)
**Components**: `scripts/master_pipeline.py`, `data_harvested/` (`105` Parquet tables + `manifest.json`), `models/tabular_foundation_model.pt` (`3,269,206` params).
**Server**: `gilhost1` (NVIDIA H200, `CUDA_VISIBLE_DEVICES=5`, `torch.bfloat16`).
**Corpus Composition (Verified from `data_harvested/manifest.json`)**:
- `105` tables (`94` OpenML, `11` HuggingFace), `3,102,256` stored rows, `6–34` columns; IEEE-CIS excluded.
- **Important Skew**: `78/105` tables are OpenML Forex bar streams; `anchor_paysim.parquet` and `anchor_tabformer.parquet` are absent (failed silently during download).
**Model & Training Config (Verified from `master_pipeline.py` & `tabular_foundation_model.pt`)**:
- 4-layer `TabularCausalTransformer` (`d_model=256`, 8 heads, `dim_feedforward=512`, `max_seq_len=256`, `vocab_size=2134`, `3,269,206` total parameters).
- Pretraining sampled `200` rows per table (`21,000` rows -> `2,625` packed sequences), trained for `5,000` steps (batch size `128`, AdamW `lr=1.5e-3`, `76.3 steps/s`).
- Loss progression: Step `0001`: `7.9633` -> Step `1000`: `0.1441` -> Step `3000`: `0.0684` -> Step `5000`: `0.0589`.
**Reported Zero-Shot Evaluation on IEEE-CIS (`data_ieee/temporal_split/`, 10k train / 5k test subsample, XGBoost)**:
- Raw Features Baseline: `ROC-AUC = 0.4931` | `PR-AUC = 0.0300`
- Learned `<EOT>` Embeddings Alone: `ROC-AUC = 0.4922` | `PR-AUC = 0.0291`
- Combined (Raw + `<EOT>` Embeddings): `ROC-AUC = 0.5345` | `PR-AUC = 0.0347`
**Critical Code Audit Findings (Must Fix Before Drawing Final Thesis Conclusions)**:
1. **Unseen-Field Bug**: `DelimitedTabularTokenizer.encode_row` only encodes keys already present in `self.schema` (exact-case match), while `clean_col` lowercased pretraining columns and `data_ieee/temporal_split/` uses Title Case (`Amount`, `Merchant Name`, `MCC`). Thus unseen IEEE-CIS columns were dropped rather than generalized!
2. **Missing `<BOS>` at Inference**: `extract_eot_embeddings()` did not prepend `<BOS>`, unlike `pack_sequences()`.
3. **Checkpoint Missing Tokenizer**: `tabular_foundation_model.pt` stores only `state_dict`, not the fitted tokenizer vocabulary/bins.
4. **Raw Baseline Anomaly (`0.4931` ROC-AUC)**: Subsampling `10k/5k` rows with default shallow XGBoost (and silent fallback label logic on lines 511–514) produced a near-random raw baseline. Audit `data_ieee/temporal_split/` and align with `01_ieee_dataset_baseline.py` first.
5. **Pretraining Overfitting / Skew**: Sampling only `200` shuffled rows/table (~74% forex bars) repeated ~244 epochs loses sequential transaction context. Next run should balance domain tables, preserve user sequences, add subword/semantic field representations, and scale model capacity (`29M–100M+`) and `max_seq_len` (`512–2048`).
