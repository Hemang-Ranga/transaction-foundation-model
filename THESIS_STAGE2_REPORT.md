# Towards a Native Tabular Foundation Model for Financial Transactions — Stage-2 Report

**M.Tech Thesis, Stage-2 evaluation** · Hemang Ranga (CS25MTECH14005), IIT Hyderabad · December 2026
Code: `tfm2/` (this report's experiments) · Raw logs: `runs/logs/` · Machine-generated tables: `runs/RESULTS.md`

---

## Abstract

Transaction foundation models (TFMs) such as NVIDIA's TFM blueprint serialise every transaction into a *fixed*
grammar of fused `field=value` tokens, so each new data source must first be hand-mapped onto that schema.
This thesis studies a **schema-agnostic** alternative: a causal decoder over a *delimited, variable-length*
serialisation `<BOS> <FIELD> VALUE <EOF> … <EOT>` in which field names are spelled with shared word pieces,
numbers are encoded by magnitude, missing fields are omitted, and every transaction is embedded conditioned on
the customer's own past. Stage 2 (i) audits the intermediate V1 prototype and **retracts** its zero-shot result,
which was computed on the wrong dataset with fabricated labels and a contaminated corpus; (ii) rebuilds the
pipeline (`tfm2/`) and evaluates it on the real IEEE-CIS benchmark (590,540 transactions, chronological split
identical to Stage 1) under a fixed protocol with seeds, bootstrap CIs, a raw-feature baseline and a
random-initialisation control. Main findings: hand-mapping IEEE-CIS to the fixed 12-field schema costs **62% of
the achievable AP** (0.534 → 0.202); on the native schema, label-free features of the proposed TFM reach
**AP 0.47 (87% of a supervised XGBoost on raw features)**, with pretraining improving them 1.2–2.5× over the
random control; the delimited grammar matches the fused grammar in representation quality when compute is
epoch-matched and avoids the collapse of last-token pooling; the **entity key** used to build customer histories
decides whether history helps at all (+14% AP for hand-crafted history with an account-level key); multi-table
pretraining gives ≈4× in-domain compute efficiency in the LM objective but no zero-shot transfer yet. No
frozen or fine-tuned TFM representation beats gradient-boosted trees on raw IEEE-CIS features under a fixed
protocol (best combinations add ≈ +0.01 ROC-AUC, not AP), which sets the agenda for the rest of the thesis (§7).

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
* **Downstream protocol (identical for every feature set).** XGBoost-hist (CPU, 32 threads), lr 0.05, depth 8,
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
| mapped 12-field schema (Stage 1) | 12 | 0.2017 ± 0.0013 | 0.7995 ± 0.0032 |
| mapped + hand-crafted history (Stage-1 customer key `uid1`) | 22 | 0.1980 ± 0.0027 | 0.8046 ± 0.0022 |
| mapped + hand-crafted history (**entity key `uid2`**, §5.4) | 22 | **0.2302 ± 0.0030** | **0.8352 ± 0.0019** |
| **native IEEE-CIS columns** | 45 | **0.5339 ± 0.0018** | **0.9113 ± 0.0015** |
| native + hand-crafted history (`uid1` / `uid2`) | 55 | 0.5348 ± 0.0031 / 0.5343 ± 0.0018 | 0.9140 / 0.9138 |

Mapping IEEE-CIS onto the fixed TabFormer grammar (as required by the fixed-schema TFM in Stage 1) throws away
most of the predictive signal: AP falls from 0.534 to 0.202 (−62%). (Stage 1 reported 0.1657 for the mapped
schema with a different XGBoost configuration; our protocol is stronger and is used for every comparison here.)
This is the quantitative motivation for a schema-agnostic TFM: the cost of forcing a source into a fixed schema
dwarfs any lift the embedding can provide (+0.014 AP in Stage 1).

![Cost of forcing IEEE-CIS into a fixed schema](runs/figures/schema_cost.png)


### 5.2 RQ1 — serialisation format under identical data/model/compute (mapped view, K=15 history)

Table 2. Held-out value-token loss (val-period windows) and downstream test AP (mean ± s.d., 3 seeds;
PCA-64 embeddings). Raw-feature reference: **AP 0.2017 ± 0.0013**.

| Model (26–27M params) | tok/tx | train / val value loss | emb-only AP: `eot` | `mean` | `prev` | best raw+emb AP |
|---|---|---|---|---|---|---|
| random-init control (open arch.) | 50.5 | — | 0.1168 ± .0039 | 0.1123 ± .0049 | 0.1223 ± .0011 | 0.1766 |
| fused, 4k steps (≈46 epochs) | 12.0 | 0.069 / 0.660 | **0.0617** ± .0011 (last token) | 0.1311 ± .0032 | 0.1188 ± .0045 | 0.1807 |
| fused, 1k steps (≈11 epochs, epoch-matched) | 12.0 | 0.951 / 1.031 | 0.1272 ± .0013 (last token) | 0.1353 ± .0016 | 0.1031 ± .0048 | 0.1806 |
| delimited (V1 grammar, fixed) | 36.2 | 0.827 / 1.136 | 0.1392 ± .0035 | 0.1052 ± .0035 | 0.1271 ± .0028 | 0.1742 |
| **open** (proposed) | 50.5 | 0.606 / 0.686 | 0.1369 ± .0025 | 0.1348 ± .0048 | **0.1404** ± .0004 | **0.1836** |

Pretraining-seed replicate (seed 1, same data/protocol) for the two key models — emb-only AP:

| Model | `eot` (fused: last token) seed 0 / 1 / **mean** | `mean` seed 0 / 1 / **mean** | `prev` seed 0 / 1 / **mean** |
|---|---|---|---|
| open | 0.137 / 0.150 / **0.143** | 0.135 / 0.121 / **0.128** | 0.140 / 0.139 / **0.140** |
| fused, 1k (epoch-matched) | 0.127 / 0.104 / **0.116** | 0.135 / 0.118 / **0.127** | 0.103 / 0.138 / **0.121** |

Pretraining-seed variance (±0.01–0.02 AP) is larger than XGBoost-seed variance (±0.002–0.005), so single-seed
format differences below ≈0.02 should not be over-read. The one difference that holds on both seeds is the
summary token: open `<EOT>` beats fused last-token pooling on each seed (0.137 vs 0.127; 0.150 vs 0.104;
mean +0.027 AP, +23%).

Findings.
1. **Pretraining is doing something real.** Every trained model's best embedding beats the random-initialised
   control (open `eot` AUC 0.764 vs 0.704; AP 0.137 vs 0.117, ≈+17% relative). The control is essential: random
   causal features of the same tokens already reach AP 0.12 because they re-encode the raw fields.
2. **Formats are close as representations when compute is epoch-matched** (best emb-only AP, seed 0:
   open 0.140, delimited 0.139, fused-1k 0.135; seed-ensemble CIs overlap); averaged over two pretraining seeds the
   open grammar's best pooling is ahead (0.143 vs 0.127). The delimited formats buy
   variable length, missing-field omission and unseen-schema encoding at no loss in representation quality, but
   cost 3–4× more tokens per transaction — the price of the grammar, to be reduced in future work (§7.1).
3. **Last-token pooling is fragile.** At equal compute the fused model sees its 5.7M-token stream 46 times,
   memorises it (train/val value loss 0.069/0.660) and its last-token embedding collapses to AP 0.062, while mean
   pooling of the same model stays at 0.131. The delimited models never show this collapse.
4. **No frozen representation improves on the raw features under a fixed protocol**: every raw+emb set
   (≤ 0.184) is below raw (0.2017), including random-init embeddings (0.177). Stage 1 reported a +0.014 AP lift
   using *per-feature-set* hyper-parameter search; under one fixed protocol the lift does not reproduce, so it
   should not be claimed. Diagnostics (`runs/results/open_h15_diag.json`): fewer PCA components hurt less
   (8 comps: 0.194; 64 comps: 0.184, single seed), a linear probe on the full 512-d embedding reaches AP 0.112;
   the label-efficiency curve (`le_open_h15_labeleff.json`) shows raw > raw+emb at **every** label budget from 1%
   to 100% of training labels. On the 12-field mapped view the embeddings mostly re-encode the 12 raw columns.

![Label efficiency](runs/figures/label_efficiency.png)

### 5.3 RQ2 — pooling
Within each model (Table 2): in the **delimited** grammar `<EOT>` pooling is clearly best (0.139 vs mean 0.105);
in **open** all three positions are equivalent (0.135–0.140); in **fused** the last token is the worst choice and
collapses under over-training. Interpretation: `<EOT>` is a *constant input token*, so its hidden state is pure
context (a learned summary slot), whereas the fused last token's state is dominated by its own value
(e.g. `MCC=credit`) and by the next-field prediction it is trained for. Recommendation: `<EOT>` (or mean) pooling,
never fused last-token pooling.

### 5.4 RQ3 — history, velocity and entity resolution

Table 3. Open format, mapped view. Emb-only test AP (PCA-64) and raw+emb ROC-AUC.

| Model / context | ctx tokens (mean) | emb `eot` AP | emb `mean` AP | raw+best FM features AP | raw+best FM features AUC |
|---|---|---|---|---|---|
| open, K=15, Stage-1 key `uid1` | 486 | 0.1369 | 0.1348 | 0.1836 | 0.7925 |
| open + velocity field, K=0 (row only) | 58 | 0.0892 | 0.1341 | 0.1720 | 0.7846 |
| open + velocity field, K=3 | 191 | 0.1090 | 0.1335 | 0.1739 | 0.7965 |
| open + velocity field, K=15 | 558 | 0.1049 | 0.1370 | 0.1827 | 0.7995 |
| open + velocity field, K=15, **entity key `uid2`** | 249 | 0.1212 | 0.1221 | 0.1861 (raw+nll+emb) | **0.8126** |
| *reference: raw* | — | — | — | 0.2017 | 0.7995 |
| *reference: raw + hand-crafted history (`uid2`)* | — | — | — | **0.2302** | **0.8352** |

Findings.
1. Customer history helps the `<EOT>` summary (0.089 → 0.105–0.109 AP from K=0 to K≥3) but not mean pooling,
   which is consistent with `<EOT>` being the position that aggregates context.
2. An explicit velocity field ("seconds since previous") does not improve the frozen representation
   (0.137 → 0.105 `eot`, 0.135 → 0.137 `mean`).
3. **Entity resolution dominates.** The Stage-1 customer proxy (`card1–5 + addr + e-mail`, 6.2 tx/customer)
   makes customer history useless even for hand-crafted features (0.198 vs 0.202). The account-level key
   `uid2 = card1 + addr1 + (day − D1)` (D1 = days since the card/account was opened; 2.7 tx/key) turns the same
   10 hand-crafted history features into a **+14% AP / +0.036 AUC** gain. Re-training the FM on `uid2` sequences
   raises the AUC of raw+FM features from 0.793 to **0.813** (above raw, 0.800), but AP stays below raw and well
   below the hand-crafted `uid2` features. A sequence TFM can only exploit history if sequences are built on the
   right entity; this is a design decision that the TFM literature (including NVIDIA's blueprint) leaves implicit.

### 5.5 RQ4 — generative surprisal features (negative result)
Per-field surprisal alone: open 0.093, delimited 0.118, fused 0.081–0.095 AP; **the random-init model's
"surprisal" scores higher (0.128)** because an untrained model's NLL is essentially a count of present
tokens, i.e. the *missingness pattern*, which is predictive in IEEE-CIS. Adding surprisal to raw features does not
help (≤ 0.181). The hypothesis "fraud = behaviour that is unlikely given the customer's own history" is therefore
not supported on IEEE-CIS. A plausible reason is the labelling rule of this benchmark: after a chargeback the
*account* (and its subsequent transactions) is labelled fraudulent, so fraud is a persistent property of an entity
rather than a deviation from that entity's past — surprisal relative to one's own history is the wrong signal
there. It should be re-tested on a benchmark with transaction-level fraud (e.g. TabFormer, Sparkov), see §7.2.

### 5.6 Native IEEE-CIS schema (45 original columns; the setting a schema-agnostic TFM is built for)

Table 4. Same protocol. `open` = proposed grammar on raw column names (`TransactionAmt`, `card1`, `C13`, `M4`,
`DeviceInfo`, …; 211 tok/tx, K=4 history); `fused` = NVIDIA-style grammar fitted to the same 45 columns
(45 tok/tx, K=15). Raw native XGBoost: **AP 0.5339 / AUC 0.9113**.

| Feature set | fused AP | open AP | open AUC |
|---|---|---|---|
| emb `eot` (fused: last token) | 0.2080 | 0.3034 | 0.8405 |
| emb `mean` | **0.4219** | 0.4080 | 0.8736 |
| per-field surprisal (`nll`) | 0.4253 | **0.4670** | 0.8762 |
| raw + emb `eot` | 0.5146 | 0.5182 | 0.9105 |
| raw + emb `mean` | 0.5189 | 0.5163 | 0.9092 |
| raw + `nll` | 0.5253 | 0.5308 | 0.9117 |
| *random-init control (open): emb `eot` / `mean` / `nll`* | — | *0.1822 / 0.1641 / 0.3855* | *0.759 / 0.748 / 0.864* |

![Native-schema label-free features](runs/figures/native_label_free.png)

Findings.
0. **Pretraining clearly matters on the native schema**: against the identical random-initialised model, mean-pooled
   embeddings go from AP 0.164 to 0.408 (2.5×), `<EOT>` from 0.182 to 0.303 and surprisal from 0.386 to 0.467.
   (An untrained model's "surprisal" already scores 0.386 because it encodes which of the 45 fields are missing —
   missingness is highly informative in IEEE-CIS.)
1. With the native schema the label-free FM representations become strong: **per-field surprisal alone reaches
   AP 0.467 (87% of the supervised raw-feature model)**, ahead of mean-pooled embeddings (0.408) and `<EOT>`
   (0.303). Surprisal is the best frozen representation in the rich-schema setting, the opposite of the mapped
   view (§5.5) — with 45 heterogeneous fields, "how unusual is each field for this customer" is informative.
2. `open` beats `fused` on the generative signal (surprisal 0.467 vs 0.425) and on `<EOT>` vs last-token pooling
   (0.303 vs 0.208), while mean-pooled embeddings are on par.
3. As on the mapped view, nothing improves the supervised raw-feature XGBoost (best raw+FM 0.531 vs 0.534):
   IEEE-CIS raw columns are already highly engineered by Vesta (C-counts, D-time-deltas, M-matches), which is
   exactly the information a sequence model would otherwise have to learn.

### 5.7 Fine-tuning instead of frozen features (mapped view, open + velocity, K=15)

Linear head on the `<EOT>` state, end-to-end, BCE, lr 1e-4 (head ×10), batch 128, ≤3,000 steps, best step by
validation AP; val-tuned rank blend with the raw XGBoost model.

| Initialisation | best step | val AP | test AP | test AUC | blend w | blend test AP | blend test AUC |
|---|---|---|---|---|---|---|---|
| random | 3,000 | 0.151 | 0.120 | 0.763 | 0.00 | 0.2005 (= raw) | 0.797 |
| **pretrained (open + velocity)** | 2,500 | **0.171** | **0.134** | **0.775** | 0.35 | 0.1977 | **0.809** |

Pretraining improves fine-tuning (+0.014 test AP, +0.020 val AP, +0.012 AUC over identical random-init training; caveat: the random-init run was still improving at its last step, so the gap at convergence may be smaller),
and only the pretrained model receives non-zero weight in the blend, where it raises ROC-AUC by +0.011 over raw
XGBoost at unchanged AP. The fine-tuned transformer alone remains well below gradient boosting on raw features —
in line with the well-documented strength of tree ensembles on tabular data (Grinsztajn et al., NeurIPS 2022).

### 5.8 RQ5 — transfer from the multi-table corpus

Corpus (`runs/data/corpus_open_dt/meta.json`): of V1's 105 harvested tables, 75 Forex tables beyond the cap and 8
duplicate schemas were removed, leaving **22 harvested tables + PaySim (400k rows) = 23 tables**, 983,571 rows,
87.3M tokens; 4 tables with customer keys ordered by time; IEEE-CIS excluded. (V1 itself trained on only 200 rows per
table, 21,000 rows in total, for ≈244 epochs.)

Table 5a. What the 23 corpus tables actually contain.

| Kind | Tables | Rows | Tokens | Share of tokens / of sampled windows (α=0.5) |
|---|---|---|---|---|
| Transaction-level (PaySim, Sparkov-style card fraud, 2 Nigerian banking, TSB fraud, ULB card ×2 anonymised `V1…V28`) | 7 (4 with customer keys) | 700,000 | 55.0M | 63% / 50% (keyed: 28%) |
| Customer-level credit / loan / bank-marketing (one row per applicant; Taiwan default appears 3× under different column names) | 10 | 160,807 | 19.2M | 22% |
| Not transactions (2 Forex price series, a physics table mislabelled `give_me_some_credit`, telecom churn mislabelled `heloc`, insurance, an aggregate-indicator table) | 6 | 122,764 | 13.1M | 15% |

Six tables have anonymous column names (`V1…`, `x1…`, `A1…`), which give the open grammar's shared field words nothing
to share. "105 tables" therefore amounted to ~7 transaction tables, of which 4 have customer sequences.
`corpus_open_dt` = 27.9M params (vocab 5,059), 8,000 steps. All three IEEE models below share the corpus
tokenizer, so they differ only in initialisation / in-domain budget.

Table 5. Held-out (val-period) loss on IEEE-CIS and downstream AP (mapped view, K=15).

| Model | in-domain steps | val value loss | val field loss | emb `eot` AP | emb `mean` AP | `nll` AP | best raw+FM AP |
|---|---|---|---|---|---|---|---|
| corpus model, **zero-shot** | 0 | 9.71 | 9.62 | 0.102 | 0.124 | 0.117 | 0.192 (raw+nll) |
| scratch | 1,000 | 0.718 | 0.007 | 0.139 | 0.141 | 0.119 | 0.191 |
| **corpus-initialised** | 1,000 | **0.643** | 0.007 | 0.122 | 0.107 | 0.103 | 0.166 |
| reference: in-domain only (own tokenizer) | 4,000 | 0.632 | 0.007 | 0.105 | 0.137 | 0.093 | 0.183 |

Findings.
1. **Zero-shot does not work yet**: on an unseen schema the corpus model is worse than uniform on IEEE values
   (9.7 nats; ln|V| = 8.5) — it has never seen these field names in this order — and its frozen features are at
   random-initialisation level.
2. **Transfer is real in the pretraining objective**: with the same 1,000 in-domain steps, corpus initialisation
   lowers held-out value loss from 0.718 to 0.643, i.e. to within 0.011 of a model trained 4× longer in-domain
   (≈4× in-domain compute efficiency).
3. **…but it does not reach the frozen downstream features** (corpus-initialised embeddings are not better than
   scratch). Lower LM loss on values ≠ more fraud-relevant summaries; this decoupling is itself a finding and
   argues for evaluating TFM transfer with fine-tuning and data-efficiency curves rather than frozen features
   (roadmap §7.3).


---

## 6. Discussion

**What Stage 2 establishes.**
1. *Methodological reset.* The V1 zero-shot claim is withdrawn (§2); every number in this report comes from a
   fixed, leakage-free protocol with seeds, CIs, a raw-feature baseline and a random-initialisation control — the
   control alone changes the reading of several results (e.g. "surprisal" of an untrained model encodes
   missingness; random causal features already give AP 0.12).
2. *The case for schema-agnostic TFMs is quantitative.* Forcing IEEE-CIS into the fixed 12-field grammar costs
   62% of the achievable AP before any model is trained (§5.1). A TFM that reads the native schema is therefore
   not a convenience but a prerequisite. On the native schema the label-free open-grammar TFM features reach
   0.47 AP (87% of the supervised model) and pretraining improves them 1.2–2.5× over the random control (§5.6).
3. *The delimited grammar costs nothing in representation quality* when compute is epoch-matched (§5.2) and is
   more robust than fused last-token pooling, which collapses under over-training; `<EOT>` behaves as a learned
   summary slot (§5.3). Its real cost is sequence length (3–4× tokens per transaction).
4. *Sequence models need the right entity.* The customer key, not the architecture, decides whether history is
   useful (§5.4). This is a first-class design variable that should be reported with every sequential TFM result.
5. *Pretraining transfers in the LM objective* (corpus-initialised IEEE model reaches lower value-token loss than
   scratch at equal in-domain steps, §5.8) and *improves fine-tuning* (§5.7).

**What it does not establish (honest negatives).**
* No frozen FM representation, and no fine-tuned FM, beats gradient-boosted trees on the raw features of
  IEEE-CIS under a fixed protocol; the best combinations improve ROC-AUC by ≈ +0.01 but not AP. The Stage-1 claim
  of a +14.5% AP lift from embeddings should be presented as "within the variance of per-feature-set
  hyper-parameter search", not as a gain.
* Zero-shot transfer from the current public multi-table corpus is at the level of a random-initialised model on
  IEEE-CIS (§5.8): the corpus (23 de-duplicated, mostly cross-sectional tables) is not yet a transaction corpus.

**Threats to validity.** Single benchmark (IEEE-CIS) whose labels are account-level; one model size (26–28M);
one pretraining seed per configuration (downstream seeds only); fixed (not tuned) XGBoost hyper-parameters for all
feature sets — chosen deliberately for comparability, but tuned settings could change absolute numbers; the native
view uses 45 of 434 columns; the HF mirror of IEEE-CIS was checked only through row counts and fraud rates
(590,540 rows, 3.50% fraud; split counts identical to Stage 1).

---

## 7. Roadmap for the remainder of the thesis

Ordered by expected value for the final thesis; each item states the hypothesis and the falsifying experiment.

0. **Entity-aware sequence construction.** Learn or search the entity key (card / account / device / e-mail) and
   feed *multiple entity histories* (the card's, the device's, the e-mail's) as parallel context segments; §5.4
   shows the key decides whether history helps at all.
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
