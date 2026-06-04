#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MatRisk AI — Production Inference Script
=========================================
Loads a serialised Pipeline and scores new bridge inspection records.

Usage
-----
    python inference.py --input new_bridges.csv --output predictions.csv

Input CSV schema must include the same columns used during training:
    age_years, design_life_years, corrosion_rate_mm_yr, adt, deck_area_sqft,
    tensile_strength_MPa, yield_strength_MPa, paris_C, paris_m,
    original_thickness_mm, remaining_thickness_mm, fatigue_cycles_millions,
    replacement_cost_M, loan_outstanding_M, insurance_premium_K_yr,
    bridge_type, material, location, corrosion_environment,
    last_inspection_date   (format: YYYY-MM-DD)

Optional: year_built (dropped automatically if present)

Output columns added:
    is_high_risk_pred     — binary prediction (1 = at risk)
    risk_probability      — calibrated probability of being at risk [0, 1]
    risk_tier             — ["CRITICAL", "ELEVATED", "NORMAL"]
"""

import argparse
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

MODEL_PATH = Path("/Users/venkatpavanbandaru/Downloads/project_intern/outputs/models/matrisk_xgboost.joblib")

# ── Feature engineering  (must mirror training pipeline exactly) ───────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same feature engineering applied during training."""
    df = df.copy()

    # Thickness loss: core material degradation signal
    df["thickness_loss_pct"] = (
        (df["original_thickness_mm"] - df["remaining_thickness_mm"])
        / df["original_thickness_mm"].clip(lower=1e-6)
    ) * 100

    # Life consumed: fraction of design life used
    df["life_consumed_pct"] = (
        df["age_years"] / df["design_life_years"].clip(lower=1)
    ) * 100

    # Inspection staleness
    df["last_inspection_date"] = pd.to_datetime(
        df["last_inspection_date"], errors="coerce"
    )
    ref_date = pd.Timestamp("2024-01-01")
    df["years_since_inspection"] = (
        (ref_date - df["last_inspection_date"]).dt.days / 365.25
    ).fillna(df["age_years"].median())

    return df

# ── Risk tier thresholds ────────────────────────────────────────────────
def assign_risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "CRITICAL"
    elif prob >= 0.35:
        return "ELEVATED"
    else:
        return "NORMAL"

def run_inference(input_path: str, output_path: str) -> None:
    print(f"Loading model from: {MODEL_PATH}")
    payload  = joblib.load(MODEL_PATH)
    pipeline = payload["pipeline"]
    meta     = payload["metadata"]

    print(f"Model: {meta.get('model_name', 'Unknown')}")
    print(f"Trained on: {meta.get('train_date', 'Unknown')}")
    print(f"Training ROC-AUC: {meta.get('roc_auc', 'N/A')}")

    # Load + preprocess input
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df):,} records from {input_path}")

    df_feat = engineer_features(df)

    # Predict
    predictions  = pipeline.predict(df_feat)
    probabilities = pipeline.predict_proba(df_feat)[:, 1]

    # Attach outputs to original dataframe
    df["is_high_risk_pred"] = predictions
    df["risk_probability"]  = probabilities.round(4)
    df["risk_tier"] = [assign_risk_tier(p) for p in probabilities]

    # Summary
    n_critical = (df["risk_tier"] == "CRITICAL").sum()
    n_elevated = (df["risk_tier"] == "ELEVATED").sum()
    n_normal   = (df["risk_tier"] == "NORMAL").sum()
    print(f"\nRisk Tier Summary:")
    print(f"  CRITICAL (prob ≥ 0.70): {n_critical:,}")
    print(f"  ELEVATED (0.35–0.70)  : {n_elevated:,}")
    print(f"  NORMAL   (< 0.35)     : {n_normal:,}")

    df.to_csv(output_path, index=False)
    print(f"\nPredictions saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MatRisk AI Bridge Risk Scoring")
    parser.add_argument("--input",  required=True, help="Input CSV path")
    parser.add_argument("--output", default="matrisk_predictions.csv")
    args = parser.parse_args()
    run_inference(args.input, args.output)