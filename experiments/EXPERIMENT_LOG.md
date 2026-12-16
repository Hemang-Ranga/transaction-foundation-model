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

## Experiment 5: 105-Table Foundation Pretraining & Zero-Shot IEEE-CIS Evaluation (Recovered in Repo — **RETRACTED**, see Experiment 6)

> **Retraction (16 Dec 2026).** The metrics below were computed on the ULB credit-card table (not IEEE-CIS), whose labels were all zero and replaced by fabricated positives (`y[:3%] = 1`), and that table was also part of the pretraining corpus. They carry no information about the model. Kept for the record only.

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

---

## Experiment 6: Audit of Experiment 5 (Stage 2, `tfm2/audit_v1.py`)
**Date**: 16 Dec 2026 · **Server**: `gilhost1` (H200, GPU 7), venv `~/TFM/venv`.
**Question**: Are the Exp-5 numbers valid evidence of zero-shot transfer to IEEE-CIS?
**Method**: Inspect `data_ieee/temporal_split/*.parquet`; re-load OpenML-1597 to check the label dtype; refit the V1 tokenizer exactly as `master_pipeline.py` and encode (a) the Exp-5 evaluation table and (b) real IEEE-CIS.
**Results** (`runs/results/audit_v1.json`):
- Evaluation parquet = ULB credit-card table (`V1..V28, Amount, is_fraud`; 227,845 / 56,962 rows), produced by the OpenML-1597 fallback. Not IEEE-CIS.
- `is_fraud` is 0 for every row: OpenML returns categorical `'0'/'1'`, so `(y == 1)` kept 0 of 492 frauds. The evaluation fallback then set the first 3% of sampled rows to 1 → labels are random.
- Refit V1 vocabulary = 2,134 tokens (matches checkpoint). V1 encodes 29/29 columns of the evaluation table (it was in the pretraining corpus twice → contamination) but only 2/12 columns of real IEEE-CIS (unseen-field bug).
**Conclusion**: Exp-5 is retracted. Exp-3/4 boundary accuracies are trivially 100% because every V1 value is a single token (`<EOF>` is position-determined).
**Next**: Rebuild on raw IEEE-CIS with a leakage-free protocol (Experiment 7+).

---

## Experiment 7: Real IEEE-CIS benchmark + raw baselines (Stage 2, `tfm2/ieee.py`, `tfm2/downstream.py`)
**Data**: raw Kaggle IEEE-CIS (`train_transaction` ⋈ `train_identity`, 590,540 rows) from the public HF mirror `aliceczr/ieee-fraud-detection`; chronological split identical to Stage 1 (472,006 / 56,949 / 61,585; fraud 3.51 / 3.15 / 3.70%). Views: `mapped` (Stage-1 12-field schema) and `native` (45 original columns).
**Protocol**: XGBoost hist, lr 0.05, depth 8, subsample/colsample 0.8, mcw 5, ≤3000 rounds, ES(100) on val AUPRC, seeds 0/1/2, bootstrap CI. (First pass ran XGBoost on GPU; all numbers in the report were re-run on CPU (32 threads) with the identical protocol.)
**Results**: see `THESIS_STAGE2_REPORT.md` §5.1 — mapped raw AP ≈ 0.20, native raw AP ≈ 0.54: the fixed-schema mapping discards most fraud signal.

---

## Experiment 8: Controlled serialisation comparison (fused vs delimited vs open), in-domain IEEE-CIS
**Model**: Llama-style decoder (RMSNorm/RoPE/SwiGLU, causal SDPA), d=512, 8 layers, 26.6M params; 4,000 steps × 64 × 1,024 tokens, lr 6e-4 cosine; pretraining on train-period transactions only; windows = customer histories ordered by time.
**Held-out per-class loss (val-period windows; nats/token)**:

| model | train value | val value | val field | val `<EOF>` | val `<EOT>` |
|---|---|---|---|---|---|
| open | 0.606 | 0.686 | 0.007 | 0.0003 | 0.0019 |
| open + velocity field | 0.568 | 0.632 | 0.007 | 0.0003 | 0.0275 |
| delimited (V1 grammar) | 0.827 | 1.136 | 0.013 | 0.0000 | 0.0019 |
| fused, 4k steps (~46 epochs) | 0.069 | 0.660 | — | — | — |
| fused, 1k steps (~11 epochs, epoch-matched to open) | 0.951 | 1.031 | — | — | — |

**Observation**: field and delimiter tokens are learned to ≈0 nats — all information is in value tokens, so total loss is not a meaningful metric across grammars. Fused at equal steps memorises its 5.7M-token stream (train/val ratio ≈ 10×).
**Downstream**: see `THESIS_STAGE2_REPORT.md` §5.2–5.5.

---

## Experiment 9: Pooling, history length and velocity field (open grammar, mapped view)
`<EOT>` pooling: best in delimited grammar (AP 0.139 vs mean 0.105); fused last-token pooling collapses when over-trained (0.062). History K=0→3→15 raises `<EOT>` AP 0.089→0.109→0.105; mean pooling flat (~0.134). Velocity field does not help frozen features. (`runs/results/ieee_open_dt_h{0,3,15}.json`)

## Experiment 10: Entity resolution (`tfm2/uid_probe.py`, `ieee_open_dt_uid2`)
Stage-1 key (card1–5+addr+email, 6.2 tx/key) vs `uid2 = card1+addr1+(day−D1)` (2.7 tx/key). Hand-crafted history: mapped AP 0.198 → **0.230**, AUC 0.805 → 0.835. FM trained on uid2 sequences: raw+FM AUC 0.813 (raw 0.800), AP 0.186 (< raw 0.202).

## Experiment 11: Generative surprisal + native schema (`native_open_dt`, `native_fused`, random control)
Native view (45 columns): open-grammar surprisal alone AP **0.467** (raw XGBoost 0.534), mean-emb 0.408, `<EOT>` 0.303; random-init control 0.386 / 0.164 / 0.182; fused grammar 0.425 / 0.422 / 0.208 (last token). No raw+FM set exceeds raw (best 0.531). Mapped view: surprisal weak (0.09–0.12), random control higher (0.128, missingness).

## Experiment 12: Fine-tuning (`tfm2/finetune.py`)
Pretrained open+velocity: val AP 0.171, test AP 0.134, AUC 0.775; random init: 0.151 / 0.120 / 0.763. Val-tuned rank blend with raw XGBoost: pretrained AUC 0.809 (raw 0.800), AP 0.198 (raw 0.200); random-init gets blend weight 0. Label-efficiency (frozen, `le_open_h15`): raw > raw+emb at 1/3/10/30/100% of labels.

## Experiment 13: Multi-table corpus transfer (`corpus_open_dt`, `zs_scratch_1k`, `zs_cont_1k`)
Corpus: 22 of the 105 harvested tables (75 Forex over cap + 8 duplicate schemas removed) + PaySim 400k = 23 tables, 983,571 rows (7 transaction-level, 4 with customer keys; 10 customer-level credit; 6 non-transaction); 87.3M tokens; 8k steps, 27.9M params. Zero-shot on IEEE: val value loss 9.71 (fails), frozen features at random level. 1k in-domain steps: corpus-init val value loss **0.643** vs scratch 0.718 (4k-step in-domain model: 0.632) — ≈4× compute efficiency in LM loss; frozen downstream features not better than scratch (emb AP 0.107–0.122 vs 0.139–0.141).

## Experiment 14: Pretraining-seed replicate (`ieee_open_s1`, `ieee_fused_1k_s1`)
Emb-only AP seed 0 / seed 1: open `<EOT>` 0.137 / 0.150, `mean` 0.135 / 0.121; fused-1k last-token 0.127 / 0.104, `mean` 0.135 / 0.118. Pretraining-seed variance (±0.01–0.02) exceeds XGBoost-seed variance; open `<EOT>` > fused last-token on both seeds.
