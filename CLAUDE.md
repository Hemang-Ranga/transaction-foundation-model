# CLAUDE.md — Project Context for Claude Code

This repository contains **Hemang Ranga's M.Tech Thesis** building on NVIDIA's Transaction Foundation Model (TFM) toward a **schema-agnostic Native Tabular Foundation Model** using variable-length delimited serialization (`<BOS> <FIELD_1> VALUE_1 <EOF> ... <EOT>`).

## First Files to Read
1. **`THESIS_STAGE2_REPORT.md`** — Stage-2 research report: V1 audit (Exp-5 retracted), V2 method, controlled experiments on real IEEE-CIS, roadmap.
2. **`experiments/EXPERIMENT_LOG.md`** — Experiments 0–8+ (Exp-5 retracted; Exp-6 = audit).
3. **`runs/RESULTS.md`** — auto-generated tables from `runs/results/*.json` (`python -m tfm2.report`).
4. **`docs/STAGE2_EXPLAINED.pdf`** — plain-language companion guide (theory, past-work recap, results, 30-min talk plan, viva Q&A); source `docs/STAGE2_EXPLAINED.html` (render with headless Chrome `--print-to-pdf`).
5. `AGENT_HANDOFF.md`, `THESIS_BASELINE_ANALYSIS.md` — Stage-1 / V1 history (pre-Stage-2; partially superseded).

## Current Status (Stage 2, Dec 2026)
- **V2 code = `tfm2/`** (V1 code in `experiments/`, `scripts/` kept unchanged for the record):
  `ieee.py` (raw IEEE-CIS → `data_ieee/v2/{mapped,native}.parquet`, Stage-1 split), `tokenizer.py` (formats `fused`/`delimited`/`open`),
  `data.py` (tokenised datasets, customer-ordered streams, corpus builder), `model.py` (Llama-style 26.6M decoder),
  `pretrain.py` (per-token-class loss), `embed.py` (history-conditioned embeddings + per-token surprisal), `downstream.py` (fixed XGBoost protocol, 3 seeds, bootstrap CI),
  `finetune.py`, `heldout.py`, `label_eff.py`, `diag_emb.py`, `uid_probe.py`, `audit_v1.py`, `report.py`, `test_tokenizer.py`, queue scripts `queue*.sh`, `run_eval.sh`.
- **Data (git-ignored)**: raw IEEE-CIS in `data_ieee/raw/` (public HF mirror `aliceczr/ieee-fraud-detection`), PaySim in `data_anchor/paysim/`, `data_harvested/` corpus. `data_ieee/temporal_split/` is the **ULB table produced by V1's fallback — not IEEE-CIS; do not use it**.
- **Artefacts**: `runs/data`, `runs/models`, `runs/emb` git-ignored; `runs/results/*.json`, `runs/logs/*.log`, `runs/RESULTS.md`, `runs/figures/` tracked.
- **Server**: `gilhost1` (shared!). Work only inside `~/TFM`; env via `source ~/TFM/tfmenv.sh` (venv `~/TFM/venv`, all caches in `~/TFM/.cache`, HTTP proxy `192.168.60.53:3128`); GPU via `CUDA_VISIBLE_DEVICES` (GPU 7 was the free one); jobs in tmux session `tfm` via `~/TFM/job.sh NAME "cmd"`.

## Key Stage-2 Findings (details in the report)
1. V1 Exp-5 metrics were computed on the wrong table (ULB credit-card, not IEEE-CIS) with all-zero labels replaced by fabricated positives, and that table was in the pretraining corpus → retracted.
2. Mapping IEEE-CIS to the 12-field TabFormer schema costs −62% AP (raw XGBoost 0.534 native vs 0.202 mapped).
3. Entity key matters: history features with `uid2 = card1+addr1+(day−D1)` lift mapped AP 0.198 → 0.230; Stage-1 key gives nothing.
4. In-domain pretraining beats a random-init control as frozen embeddings, formats are statistically tied when epoch-matched, but frozen embeddings + XGBoost never beat raw features under a fixed protocol.

## Non-Negotiable Technical & Scientific Rules
1. **Standard Causal Attention Only** during next-token prediction (no intra-transaction bidirectional masking with CLM).
2. **Explicit Delimited Pairing**: `<BOS> <FIELD_i> VALUE_i <EOF> ... <EOT>`; omit missing fields rather than injecting padding tokens.
3. **Strict Benchmark Isolation**: Keep IEEE-CIS excluded from multi-table pretraining for zero-shot transfer; preserve chronological temporal splits; pretrain only on train-period rows.
4. **Never Delete Existing Files Without Asking**: Preserve baseline notebooks and scripts; put improved versions in cleanly named new modules or clearly tracked updates.
5. **Fixed evaluation protocol**: compare feature sets with the same XGBoost settings, 3 seeds, val early stopping; always include the raw baseline and the random-init control.
