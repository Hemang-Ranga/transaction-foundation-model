# Towards a Native Tabular Foundation Model for Financial Transactions — Stage-2 Report

**M.Tech Thesis, Stage-2 evaluation** · Hemang Ranga (CS25MTECH14005), IIT Hyderabad · December 2026
Code: `tfm2/` (this report's experiments) · Raw logs: `runs/logs/` · Machine-generated tables: `runs/RESULTS.md`

---

## Abstract

Transaction foundation models (TFMs) such as NVIDIA's TFM blueprint serialise every transaction into a
*fixed* grammar of fused `field=value` tokens, so each new data source must first be hand-mapped onto that
schema. This thesis studies a **schema-agnostic** alternative: a causal decoder over a *delimited, variable-length*
serialisation `<BOS> <FIELD> VALUE <EOF> … <EOT>` in which field identity is spelled with shared word pieces,
numbers are encoded by magnitude, missing fields are omitted, and every transaction is embedded *conditioned on
the customer's own past*. Stage 2 first audits the intermediate (V1) prototype and shows that its headline
zero-shot result was produced on the wrong dataset with fabricated labels; it then rebuilds the pipeline (V2)
and evaluates it under a controlled, leakage-free protocol on the real IEEE-CIS fraud benchmark
(590,540 transactions, chronological split identical to Stage 1). See §5 for results.

---

## 1. Research questions

| # | Question | Where answered |
|---|---|---|
| RQ1 | Does delimited variable-length serialisation (`<EOF>`/`<EOT>`) produce representations at least as useful as the fixed fused grammar of the NVIDIA TFM, under identical data, model, compute and evaluation? | §5.2 |
| RQ2 | Is `<EOT>` pooling a better transaction embedding than mean pooling / the preceding token under causal attention? | §5.3 |
| RQ3 | How much does the customer's transaction history (context length) contribute to the embedding? Does an explicit velocity field (time since previous transaction) help? | §5.4 |
| RQ4 | Can a causal generative TFM be used as a *conditional density model* — per-field surprisal features — and are these more useful than embeddings? | §5.5 |
| RQ5 | Does multi-table pretraining on a schema-diverse corpus transfer to an unseen schema (zero-shot / continued pretraining)? | §5.6 |
| RQ6 | What does hand-mapping a rich source schema onto a fixed 12-field grammar cost? | §5.1 |

---

## 2. Audit of the V1 prototype (Experiments 3–5)

Before extending V1, every reported number was re-derived from the recovered code, data and checkpoint
(`tfm2/audit_v1.py`, output `runs/results/audit_v1.json`). The audit changes the interpretation of
Experiment 5 completely.

| ID | Finding | Evidence | Consequence |
|---|---|---|---|
| A1 | **The "IEEE-CIS" evaluation set was not IEEE-CIS.** `data_ieee/temporal_split/{train,test}.parquet` contain columns `V1…V28, Amount, is_fraud` (227,845 / 56,962 rows): the ULB *Credit-Card-Fraud* table, written by the OpenML-1597 fallback inside `prepare_ieee_cis_splits()` because the raw IEEE CSVs were absent. | Direct inspection of the parquet files on `gilhost1`. | Exp-5 says nothing about IEEE-CIS. |
| A2 | **All labels were zero; positives were fabricated.** OpenML returns the target as categorical strings `'0'/'1'`; `(y == 1)` is therefore all-False (0 of 492 frauds kept). `evaluate_downstream_xgboost()` then executed its fallback `y[:3%] = 1`, labelling the first 3% of the (shuffled) sample as fraud. | `is_fraud` value counts = `{0: 227,845}` (train), `{0: 56,962}` (test); `(y.astype(str)=='1').sum() = 492`. | ROC-AUC 0.4931 / 0.4922 / 0.5345 are scores against random labels — chance level is the expected outcome. |
| A3 | **Train/test contamination.** The same ULB table was in the pretraining corpus twice (`openml_credit_card_fraud`, `hf_jeffrey_verdiere_creditcard`). V1's tokenizer recognised all 29/29 evaluation columns. | `v1_encoding_on_v1_eval_table.mean_fields_encoded = 29.0`. | Even with correct labels it would not have been zero-shot. |
| A4 | **Unseen-field bug.** `encode_row()` iterates over the *training* schema, not the row. On real IEEE-CIS only **2 of 12** fields are emitted; the other 10 are silently dropped. | `v1_encoding_on_real_ieee_mapped.mean_fields_encoded = 2.0`. | V1 cannot transfer to a new schema at all. |
| A5 | **Boundary metrics were trivial.** In V1 each field is followed by exactly one value token, so `<EOF>` is fully determined by position; 100% `<EOF>` accuracy (Exp-4) is guaranteed by construction. V2's per-class loss confirms delimiter/field tokens are learned to ≈0 nats within 500 steps while value tokens carry all the information (§5.2, Table 2). | Per-token-class losses logged by `tfm2/pretrain.py`. | Report value-token loss, not total loss; V1's 0.0589 total loss mostly measured trivially predictable tokens plus memorisation (2,625 sequences seen ~244 times). |
| A6 | **Corpus quality.** 78/105 tables were OpenML Forex bars; several tables are duplicates under different names (e.g. the *Give-Me-Some-Credit* table appears 6×, credit-card-clients 4×) and some names are wrong (`openml_heloc` is a telecom-churn table); the PaySim/TabFormer anchors had failed silently. | `data_harvested/manifest.json`, column-signature hashing. | V2 corpus: de-duplicated, Forex capped at 3 tables, PaySim added, temperature sampling (§3.5). |
| A7 | **Engineering.** No tokenizer saved with the checkpoint (V1 vocabulary is only recoverable by refitting — we verified the refit gives exactly 2,134 tokens); hard-coded `CUDA_VISIBLE_DEVICES=5`; single seed, no validation split, no confidence intervals; 10k/5k subsampling. | Code review. | Fixed in V2 (checkpoint bundles tokenizer + config; GPU chosen by env; 3 seeds + bootstrap CI; val-based early stopping; full splits). |

**Status of V1 claims.** Exp-1/2 (prototype, smoke test) stand as engineering milestones. Exp-3/4 stand as
*unit tests* of the grammar but are not evidence of learned boundary structure (A5). Exp-5's metrics must be
withdrawn (A1–A3). Nothing in the stage-1 NVIDIA-TFM reproduction is affected.

---

## 3. Method (V2, `tfm2/`)

### 3.1 Serialisation formats (controlled comparison)
All three formats are produced by one tokenizer class (`tfm2/tokenizer.py`) from the same column statistics,
so that only the grammar differs between runs.

| Format | Transaction serialisation | Missing value | Field identity | Tokens / tx (IEEE mapped) |
|---|---|---|---|---|
| `fused` (NVIDIA-TFM style baseline) | `amount=Q7 merchant=walmart … ` (fixed order, no delimiters) | explicit `col=<NULL>` | fused into value token | 12.0 |
| `delimited` (V1 grammar, bug-fixed) | `<FIELD:amount> <Q7> <EOF> … <EOT>` | omitted | closed per-column token | 36.2 |
| `open` (proposed) | `<F:amount> <Q7> <E:1> <M1:4> <M2:2> <EOF> <F:merchant> <F:name> <H:812> <EOF> … <EOT>` | omitted | **spelled with shared word pieces** | 50.5 (57.2 with velocity) |

### 3.2 Open-vocabulary field names
Column names are split on case/digit/punctuation boundaries (`TransactionAmt → transaction amt`,
`Merchant Name → merchant name`, `card1 → card 1`) and emitted as shared `<F:word>` tokens; unseen words map
to one of 256 hashed field buckets instead of a single `<UNK>`. A model pretrained on *amount*, *merchant*,
*city* therefore receives meaningful tokens for a new table that uses those words — the mechanism V1's
closed `<FIELD_DATASET_COL>` ids could never provide.

### 3.3 Values
* **Numbers** → `<Q:k>` (per-column quantile, 16 bins, fitted on the table's own *unlabelled* training rows) +
  magnitude tokens `<NEG>? <E:exponent> <M1:digit> <M2:digit>` (two significant digits, scale-free, needs no
  fitting). The quantile token gives column-relative rank; the magnitude tokens give absolute scale that is
  comparable across tables (e.g. an amount of 4.2e1 means the same in every table).
* **Categoricals** → shared `<V:word>` tokens for frequent corpus words (`visa`, `credit`, `gmail`, `com` …),
  otherwise one of 2,048 stable-hashed buckets (`<H:k>`), so identity (e.g. "same merchant as last time") is
  preserved even for never-seen values.
* Because values are multi-token, `<EOF>` becomes a genuine boundary decision (it fixes A5).

### 3.4 History-conditioned causal embeddings
Rows are ordered by (customer, time). The embedding of transaction *t* is read from
`<BOS> tx_{t-K} … tx_{t-1} tx_t` (K previous transactions of the same customer, left-truncated to 1,024 tokens).
Attention is strictly causal, so the embedding depends only on *t* and its past — there is no look-ahead
leakage across the chronological split, and no intra-transaction bidirectional attention (thesis rule 1).
Pooling variants from one forward pass: `eot` (final token = `<EOT>`; for `fused` this is NVIDIA's last-token
pooling), `mean` (mean over the transaction's tokens), `prev` (token before the final one).

### 3.5 Generative surprisal features (new direction)
A causal TFM is a conditional density model of the next value given the customer's history. For every field of
transaction *t* we compute the surprisal `-log p(value tokens | fields before it in t, K previous transactions)`
(`tfm2/embed.py`), giving a *C*-dimensional, interpretable vector ("how unusual was this amount / this merchant
for this customer?") plus total and max surprisal. These are schema-agnostic (one number per present field) and
need no labels.

### 3.6 Model and training
Llama-style decoder (`tfm2/model.py`): RMSNorm, RoPE, SwiGLU, PyTorch SDPA with `is_causal=True`, tied
input/output embeddings; d=512, 8 layers, 8 heads, FFN 1,376 → **26.6M parameters** (comparable to the 29M
NVIDIA baseline). AdamW (β=0.9/0.95, wd 0.1), lr 6e-4, 500-step warm-up + cosine to 10%, bf16 autocast,
batch 64 × 1,024 tokens, 4,000 steps (262M tokens) for in-domain runs. Training windows start at a transaction
boundary and are prefixed with `<BOS>`; **only train-period transactions are used for pretraining**. Multi-table
runs sample tables with temperature α=0.5 over token counts. Checkpoints bundle weights + model config +
tokenizer (fixes A7).

---

## 4. Experimental protocol

* **Data.** Raw IEEE-CIS (`train_transaction` ⋈ `train_identity`, 590,540 rows, 3.50% fraud), obtained from a
  public Hugging Face mirror of the Kaggle files. Chronological split identical to Stage 1:
  train < 2018-04-21 ≤ val < 2018-05-11 ≤ test → 472,006 / 56,949 / 61,585 rows (3.51 / 3.15 / 3.70% fraud).
  Customer proxy as in Stage 1 (`card1–5, addr1–2, P_emaildomain`).
  Two views: **mapped** (the 12-field TabFormer schema used in Stage 1) and **native** (45 original IEEE-CIS
  columns: amount, product, card1–6, addr, dist1, e-mail domains, C1–C14, D1–D4/D10/D11/D15, M1–M9, device).
* **Downstream protocol (identical for every feature set).** XGBoost-hist on GPU, lr 0.05, depth 8,
  subsample/colsample 0.8, min_child_weight 5, ≤3,000 rounds, early stopping (100) on *validation* AUPRC;
  3 seeds; we report test AP (primary, mean ± s.d.), ROC-AUC, and a 1,000× bootstrap 95% CI of the
  seed-ensemble AP. Embeddings are reduced to 64-d with PCA fitted on train rows (Stage-1 protocol).
* **Controls.** (i) raw features; (ii) raw + 10 causal hand-crafted customer-history features (count, time since
  previous 1/2 transactions, previous amount, running mean, amount ratio, same-amount flag, #tx in last
  1h/1d/7d) — the honest "feature engineering" competitor; (iii) a **random-initialised** model with identical
  architecture, tokenizer and context (tests whether pretraining matters at all).
* **Isolation.** IEEE-CIS never enters the multi-table corpus; labels are never used before the downstream
  classifier; val/test transactions are never used for pretraining.
* **Compute.** One NVIDIA H200 (GPU 7 of the shared `gilhost1`), isolated venv inside `~/TFM`.

---

## 5. Results

*(filled from `runs/results/*.json`; see `runs/RESULTS.md` for every run)*

### 5.1 RQ6 — cost of hand-mapping the schema (raw XGBoost, no FM)

| View | # features | Test AP | Test ROC-AUC |
|---|---|---|---|
| mapped 12-field schema (Stage 1) | 12 | 0.1990 ± 0.0023 | 0.7967 ± 0.0021 |
| mapped + hand-crafted history | 22 | 0.1928 ± 0.0136 | 0.8047 ± 0.0020 |
| **native IEEE-CIS columns** | 45 | **0.5361 ± 0.0025** | **0.9137 ± 0.0014** |
| native + hand-crafted history | 55 | 0.5358 ± 0.0024 | 0.9143 ± 0.0012 |

Mapping IEEE-CIS onto the fixed TabFormer grammar (as required by the fixed-schema TFM in Stage 1) throws away
most of the predictive signal: AP falls from 0.536 to 0.199 (−63%). (Stage 1 reported 0.1657 for the mapped
schema with a different XGBoost configuration; our protocol is stronger and is used for every comparison here.)
This is the quantitative motivation for a schema-agnostic TFM: the cost of forcing a source into a fixed schema
dwarfs any lift the embedding can provide (+0.014 AP in Stage 1).

<!-- RESULTS-PLACEHOLDER -->

---

## 7. Roadmap for the remainder of the thesis

Ordered by expected value for the final thesis; each item states the hypothesis and the falsifying experiment.

1. **Native-schema TFM as the main track (RQ6 → thesis core).** The fixed-schema mapping costs −63% AP before any
   model is trained (§5.1). The headline experiment of the thesis should be "open-format TFM on the *native*
   IEEE-CIS schema (and later all 434 columns incl. V-features) vs. raw XGBoost vs. fused-grammar TFM".
   Needed: long-row handling (434 fields × ~5 tokens): field-level attention or per-field pooling into one
   vector per field ("hierarchical TFM": a field encoder feeding a transaction-level causal decoder), which also
   resolves the token-efficiency gap between `open` (57 tok/tx) and `fused` (12 tok/tx).
2. **Surprisal-as-features (RQ4) as a contribution.** If per-field surprisal transfers better than embeddings,
   develop it: (a) calibrate per customer segment; (b) attribute fraud scores to fields ("this amount was
   7 nats more surprising than usual") — interpretable fraud explanations from a generative model, which
   embeddings + PCA cannot give; (c) evaluate as an *unsupervised* fraud score (no labels at all).
3. **Cross-table transfer done properly (RQ5).** Corpus quality dominates: replace generic OpenML tables with
   event/transaction data that has customer keys (TabFormer 24M card transactions, Sparkov full 1.8M, PaySim
   full, Czech PKDD'99 bank, Santander/Rabobank-style open banking sets, AMLworld (IBM, NeurIPS'23) for
   money-laundering transfer). Measure transfer as a *data-efficiency curve*: downstream AP vs. number of
   in-domain pretraining tokens, scratch vs. corpus-initialised (the 1k-step comparison in §5.6 is the first point).
4. **Semantic field identity (Level-5 schema robustness).** Word pieces solve shared words (`amount`) but not
   synonyms (`amt`, `TransactionAmt`, `value_usd`). Replace `<F:word>` lookup with a frozen sentence-encoder
   embedding of the column name (as CARTE/TP-BERTa do for tabular data) projected into d_model; test by
   renaming IEEE columns at test time (synonym, abbreviation, other language) and measuring the downstream drop.
5. **Order/missingness robustness (Levels 2–3).** Train with random field permutation (keeps causal attention;
   the model learns all conditionals p(field_j | any subset)), then test permuted and field-dropped test sets.
   Prediction: canonical-order models degrade, permutation-trained models do not; permutation training also turns
   the TFM into an any-order imputer (fill a missing field = generate its value).
6. **Time-aware positional encoding (Stage-1 Direction 2).** Replace the velocity *field* by continuous-time
   RoPE (rotate by elapsed seconds rather than token index, à la TiSASRec/time-aware attention) and test on the
   high-velocity sub-population (customers with ≥3 tx/hour), where velocity fraud concentrates.
7. **Contrastive / joint objectives (Stage-1 Direction 3).** CLM + sequence-level InfoNCE (CoLES-style
   sub-sequence views of one customer) to make embeddings linearly separable; measured by a linear probe (not
   only XGBoost) and embeddings-only AP.
8. **Scale study.** 6M → 26M → 100M parameters × 0.1B → 1B tokens on the in-domain and corpus settings, to
   see whether representation quality (downstream AP, value-token loss) follows a scaling trend; one H200-day
   covers the grid at these sizes.
9. **Generation quality.** The same model is a synthetic-transaction generator: evaluate fidelity (per-column
   KS / TV distance, pairwise-correlation error), privacy (distance-to-closest-record) and utility
   (train-on-synthetic-test-on-real AP) against CTGAN/TabDDPM — a second use-case that fixed-grammar TFMs
   already claim and that delimited grammars must not break.

---

## 8. Reproducibility

```bash
# environment (isolated venv; all caches inside ~/TFM): see ~/TFM/tfmenv.sh on the server
python -m tfm2.ieee                                     # raw IEEE-CIS -> data_ieee/v2/{mapped,native}.parquet
python -m tfm2.audit_v1                                 # V1 audit (Section 2)
python -m tfm2.downstream --view mapped --name baseline_mapped     # raw / raw+history baselines
python -m tfm2.data ieee --view mapped --fmt open --dt --out runs/data/ieee_open_dt
python -m tfm2.pretrain --data runs/data/ieee_open_dt --out runs/models/ieee_open_dt --steps 4000
bash tfm2/run_eval.sh ieee_open_dt ieee_open_dt 15 mapped eot,mean,prev   # embeddings + surprisal -> XGBoost
python -m tfm2.data corpus --fmt open --dt --out runs/data/corpus_open_dt  # multi-table corpus (IEEE excluded)
python -m tfm2.report                                   # runs/RESULTS.md + runs/figures/
python -m tfm2.test_tokenizer                           # unit tests (6)
```
GPU is selected with `CUDA_VISIBLE_DEVICES` (nothing hard-coded). Seeds: pretraining 0; XGBoost 0/1/2.
