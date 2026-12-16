#!/usr/bin/env python3
"""
Automated Multi-Dataset Harvester for Tabular Foundation Models
Author: Hemang Ranga (M.Tech Thesis)

Discovers, downloads, cleans, and standardizes diverse financial, banking,
credit, insurance, and transactional tabular datasets from OpenML and HuggingFace.

Saves Parquet files and registry manifest.json into data_harvested/.
"""

import os
import sys
import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure single GPU isolation etiquette
os.environ["CUDA_VISIBLE_DEVICES"] = "5"

import numpy as np
import pandas as pd
import requests
import xmltodict
import openml
from datasets import load_dataset
from huggingface_hub import HfApi

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("Harvester")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data_harvested"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"

MAX_ROWS_PER_DATASET = 50000
MIN_ROWS_PER_DATASET = 50
MIN_COLS = 4
MAX_COLS = 120


def clean_column_name(col: str) -> str:
    """Standardize column names: alphanumeric + underscores, trimmed."""
    c = str(col).strip()
    c = re.sub(r"[ \t\n\r/\\-]+", "_", c)
    c = re.sub(r"[^\w]", "", c)
    c = re.sub(r"_+", "_", c).strip("_")
    return c if c else "col"


def clean_dataframe(df: pd.DataFrame, dataset_name: str) -> Optional[pd.DataFrame]:
    """
    Clean headers, drop raw unstructured high-cardinality text / URL columns,
    cast categories, and cap row count.
    """
    if df is None or len(df) < MIN_ROWS_PER_DATASET:
        logger.warning(f"[{dataset_name}] Skipping: too few rows ({len(df) if df is not None else 0})")
        return None

    # Deduplicate and sanitize column names
    clean_cols = []
    seen = {}
    for col in df.columns:
        sc = clean_column_name(col)
        if sc in seen:
            seen[sc] += 1
            clean_cols.append(f"{sc}_{seen[sc]}")
        else:
            seen[sc] = 0
            clean_cols.append(sc)
    df.columns = clean_cols

    # Sample if too large to conserve resources
    if len(df) > MAX_ROWS_PER_DATASET:
        logger.info(f"[{dataset_name}] Subsampling {len(df)} rows down to {MAX_ROWS_PER_DATASET} rows")
        df = df.sample(n=MAX_ROWS_PER_DATASET, random_state=42).reset_index(drop=True)

    # Inspect columns and drop pure noise / long unstructured text / URLs
    cols_to_drop = []
    for col in df.columns:
        series = df[col]
        # Check if text
        if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
            # Sample non-null values
            sample_vals = series.dropna().astype(str).head(100)
            if len(sample_vals) > 0:
                avg_len = sample_vals.apply(len).mean()
                has_url = sample_vals.apply(lambda x: "http://" in x or "https://" in x or "www." in x).any()
                
                # Check near-unique long IDs/hashes or raw free text paragraphs
                is_long_text = avg_len > 80
                is_url_col = has_url
                
                # High cardinality unique ID string check
                num_unique = series.nunique()
                is_pure_id = (num_unique > 0.98 * len(df)) and (avg_len > 25)

                if is_long_text or is_url_col or is_pure_id:
                    cols_to_drop.append(col)
                    logger.info(f"[{dataset_name}] Dropping column '{col}' (avg_len={avg_len:.1f}, url={is_url_col}, pure_id={is_pure_id})")

    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # Check remaining column count
    num_cols = len(df.columns)
    if num_cols < MIN_COLS or num_cols > MAX_COLS:
        logger.warning(f"[{dataset_name}] Skipping: column count {num_cols} out of range [{MIN_COLS}, {MAX_COLS}]")
        return None

    # Standardize data types: object columns with mixed types to str, category to category/str
    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype(str)
        elif pd.api.types.is_object_dtype(df[col]):
            # If contains non-nulls, cast to string where not null
            df[col] = df[col].astype(str).replace({"None": np.nan, "nan": np.nan, "<NA>": np.nan, "": np.nan})

    return df.reset_index(drop=True)


def harvest_openml(target_count: int = 35) -> List[Dict[str, Any]]:
    """Download financial, banking, credit, and fraud datasets from OpenML."""
    results = []
    logger.info("--- Starting OpenML Harvesting ---")

    # Priority curated datasets from OpenML
    curated_dids = [
        (31, "credit_g"),
        (29, "credit_approval"),
        (1597, "credit_card_fraud"),
        (1461, "bank_marketing"),
        (42477, "default_of_credit_card_clients"),
        (42468, "give_me_some_credit"),
        (43632, "heloc"),
        (44126, "bank_marketing_v2"),
        (45064, "insurance_charges"),
        (43978, "credit_risk_evaluation"),
        (44089, "bank_churn"),
        (44345, "loan_defaulter"),
        (44346, "credit_score"),
        (45024, "financial_distress"),
        (45027, "taiwan_credit"),
        (46376, "credit_card_churn"),
    ]

    # Additional OpenML tag search
    tags = ["finance", "banking", "insurance", "fraud"]
    tag_dids = []
    for tag in tags:
        url = f"https://www.openml.org/api/v1/xml/data/list/tag/{tag}/limit/60"
        try:
            r = requests.get(url, timeout=15)
            if r.status_code == 200:
                doc = xmltodict.parse(r.text)
                dlist = doc.get("oml:data", {}).get("oml:dataset", [])
                if isinstance(dlist, dict):
                    dlist = [dlist]
                for item in dlist:
                    did = int(item.get("oml:did"))
                    name = item.get("oml:name")
                    tag_dids.append((did, name))
        except Exception as e:
            logger.warning(f"Error querying tag {tag}: {e}")

    # Combine curated + tag discoveries
    candidates = curated_dids + [item for item in tag_dids if item[0] not in [c[0] for c in curated_dids]]

    for did, name in candidates:
        if len(results) >= target_count:
            break
        safe_name = clean_column_name(name).lower()
        file_path = OUTPUT_DIR / f"openml_{safe_name}.parquet"
        if file_path.exists():
            logger.info(f"[OpenML] Already exists: {file_path.name}")
            try:
                existing_df = pd.read_parquet(file_path)
                results.append({
                    "dataset_name": safe_name,
                    "source": "openml",
                    "file_path": str(file_path.relative_to(PROJECT_ROOT)),
                    "num_rows": len(existing_df),
                    "num_cols": len(existing_df.columns),
                    "columns": list(existing_df.columns),
                })
            except Exception:
                pass
            continue

        try:
            logger.info(f"[OpenML] Fetching dataset {did} ({name})...")
            d = openml.datasets.get_dataset(did, download_data=True)
            X, y, _, _ = d.get_data(target=d.default_target_attribute)
            if X is None:
                continue
            df = X.copy()
            if y is not None:
                target_col = d.default_target_attribute or "target"
                df[clean_column_name(target_col)] = y

            df = clean_dataframe(df, safe_name)
            if df is None:
                continue

            df.to_parquet(file_path, index=False)
            logger.info(f"[OpenML] Saved: {file_path.name} | Shape: {df.shape}")
            results.append({
                "dataset_name": safe_name,
                "source": "openml",
                "file_path": str(file_path.relative_to(PROJECT_ROOT)),
                "num_rows": len(df),
                "num_cols": len(df.columns),
                "columns": list(df.columns),
            })
        except Exception as e:
            logger.warning(f"[OpenML] Failed to process dataset {did} ({name}): {e}")

    logger.info(f"OpenML harvesting finished: {len(results)} tables acquired.")
    return results


def harvest_huggingface(target_count: int = 25) -> List[Dict[str, Any]]:
    """Download financial, credit, banking, and fraud tabular datasets from HuggingFace."""
    results = []
    logger.info("--- Starting HuggingFace Harvesting ---")

    # Curated tabular finance datasets on HF
    curated_hf = [
        "scikit-learn/credit-card-clients",
        "imodels/credit-card",
        "BhinnekaAI/TSB-Fraud-Tabular",
        "anmorgan24/creditcard_fraud_csv",
        "13nishit/LoanApprovalPrediction",
        "jadoscstestos/loan",
        "gratex/GNOTHEIA-synthetic-insurance-dataset-v2",
        "aramp/credit-card-fraud-detection",
        "mrm8488/fake-bank-dataset",
        "sharmaarush/financial-fraud-detection",
        "victorm27/bank-churn-modelling",
        "rohan-bh/banking_dataset",
        "aadarshsingh/financial-risk-analysis",
        "moulik/bank-customer-churn",
        "yasserh/customer-segmentation",
        "joviald/financial-distress",
    ]

    api = HfApi()
    search_queries = ["banking-transactions", "credit-card", "fraud-detection", "synthetic-financial-data", "loan-prediction"]
    searched_candidates = []
    for q in search_queries:
        try:
            ds_list = list(api.list_datasets(search=q, limit=15))
            for item in ds_list:
                searched_candidates.append(item.id)
        except Exception as e:
            logger.warning(f"Error querying HF for '{q}': {e}")

    all_hf_candidates = curated_hf + [c for c in searched_candidates if c not in curated_hf]

    for repo_id in all_hf_candidates:
        if len(results) >= target_count:
            break
        safe_name = clean_column_name(repo_id.replace("/", "_")).lower()
        file_path = OUTPUT_DIR / f"hf_{safe_name}.parquet"

        if file_path.exists():
            logger.info(f"[HF] Already exists: {file_path.name}")
            try:
                existing_df = pd.read_parquet(file_path)
                results.append({
                    "dataset_name": safe_name,
                    "source": "huggingface",
                    "file_path": str(file_path.relative_to(PROJECT_ROOT)),
                    "num_rows": len(existing_df),
                    "num_cols": len(existing_df.columns),
                    "columns": list(existing_df.columns),
                })
            except Exception:
                pass
            continue

        try:
            logger.info(f"[HF] Fetching dataset '{repo_id}'...")
            # Try loading default train split
            ds = load_dataset(repo_id, split="train")
            df = ds.to_pandas()
            if df is None or len(df) == 0:
                continue

            df = clean_dataframe(df, safe_name)
            if df is None:
                continue

            df.to_parquet(file_path, index=False)
            logger.info(f"[HF] Saved: {file_path.name} | Shape: {df.shape}")
            results.append({
                "dataset_name": safe_name,
                "source": "huggingface",
                "file_path": str(file_path.relative_to(PROJECT_ROOT)),
                "num_rows": len(df),
                "num_cols": len(df.columns),
                "columns": list(df.columns),
            })
        except Exception as e:
            logger.info(f"[HF] Could not load '{repo_id}': {e}")

    logger.info(f"HuggingFace harvesting finished: {len(results)} tables acquired.")
    return results


def sync_manifest_from_disk() -> List[Dict[str, Any]]:
    """Scan OUTPUT_DIR and rebuild manifest.json from all parquet files."""
    manifest = []
    parquet_files = sorted(OUTPUT_DIR.glob("*.parquet"))
    for p in parquet_files:
        try:
            df = pd.read_parquet(p)
            source = "openml" if p.stem.startswith("openml_") else "huggingface"
            dname = p.stem.replace("openml_", "").replace("hf_", "")
            manifest.append({
                "dataset_name": dname,
                "source": source,
                "file_path": str(p.relative_to(PROJECT_ROOT)),
                "num_rows": len(df),
                "num_cols": len(df.columns),
                "columns": list(df.columns),
            })
        except Exception as e:
            logger.warning(f"Error reading {p.name}: {e}")

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main():
    logger.info("Initializing multi-source dataset harvest...")
    logger.info(f"Output directory: {OUTPUT_DIR}")

    openml_results = harvest_openml(target_count=35)
    hf_results = harvest_huggingface(target_count=10)

    # Sync full manifest from all parquet files on disk
    all_results = sync_manifest_from_disk()

    logger.info("==================================================")
    logger.info(f"HARVESTING COMPLETE: {len(all_results)} datasets saved.")
    logger.info(f"Manifest written to: {MANIFEST_PATH}")
    logger.info("==================================================")

    # Summary table
    print("\n" + "=" * 80)
    print(f"{'Source':<12} | {'Dataset Name':<38} | {'Rows':<8} | {'Cols':<6}")
    print("=" * 80)
    for r in all_results:
        print(f"{r['source']:<12} | {r['dataset_name'][:38]:<38} | {r['num_rows']:<8} | {r['num_cols']:<6}")
    print("=" * 80)



if __name__ == "__main__":
    main()
