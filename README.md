# MatRisk AI — Predictive Material-Financial Risk Analytics

MatRisk AI is a data science project that connects material degradation signals with infrastructure risk scoring. This repository implements the verified machine learning baseline for bridge asset risk classification using material, corrosion, traffic, structural, and financial exposure features.

## Aim

The aim of this project is to build a practical AI/ML pipeline that helps identify high-risk infrastructure bridge assets from material and financial risk indicators. The model predicts whether a bridge should be classified as normal or high risk, where high risk is defined as:

```text
condition_rating <= 5
```

This baseline supports the broader MatRisk AI concept: using material science intelligence to improve financial risk modelling for infrastructure lending, insurance pricing, and asset analytics.

## What We Have Done

- Read the MatRisk AI assignment brief and implemented the available tabular ML scope.
- Loaded and audited the DS1 material properties dataset and DS3 bridge infrastructure dataset.
- Engineered bridge degradation features:
  - `thickness_loss_pct`
  - `life_consumed_pct`
  - `years_since_inspection`
- Built a leakage-safe preprocessing pipeline with imputation, scaling, and one-hot encoding.
- Dropped target-derived leakage columns such as `condition_rating` and `structurally_deficient`.
- Trained and compared two models:
  - XGBoost
  - RandomForest
- Evaluated the models using:
  - 5-fold stratified cross-validation
  - confusion matrices
  - ROC-AUC
  - Precision-Recall curves
  - F1 score
  - feature importance
- Exported trained models as Joblib artifacts.
- Verified batch inference on all 5,000 bridge records.
- Generated a PDF report summarizing the aim, methodology, results, and outputs.

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── matrisk_ml_pipeline.py
├── inference.py
├── scripts/
│   └── build_matrisk_report.py
├── outputs/
│   ├── models/
│   │   ├── inference.py
│   │   ├── matrisk_xgboost.joblib
│   │   └── matrisk_randomforest.joblib
│   ├── plots/
│   │   ├── eda_01_bridge_overview.png
│   │   ├── eda_02_bridge_correlations.png
│   │   ├── eda_03_material_overview.png
│   │   ├── model_01_cv_comparison.png
│   │   ├── eval_01_confusion_matrices.png
│   │   ├── eval_02_roc_curves.png
│   │   ├── eval_03_pr_curves.png
│   │   └── eval_04_feature_importance.png
│   └── reports/
│       ├── MatRisk_AI_Project_Report.pdf
│       ├── run_summary.md
│       └── sample_bridge_predictions.csv
```

## Datasets

The pipeline expects the MatRisk sample datasets:

- `DS1_material_properties_5500.csv`
- `DS3_infrastructure_bridges_5000.csv`

By default, the training script looks for them in:

```text
~/Downloads/MatRisk Data Set Sample/
```

You can override this path without editing the code:

```bash
export MATRISK_DATA_DIR="/path/to/MatRisk Data Set Sample"
```

## Setup

Create and activate a Python environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ is recommended.

## Run the Full Pipeline

From the project root:

```bash
python matrisk_ml_pipeline.py
```

This runs:

1. Data loading and feature engineering
2. EDA plot generation
3. Preprocessing pipeline creation
4. 5-fold stratified cross-validation
5. Final model training
6. Holdout evaluation
7. Model export
8. Inference script generation

Outputs are written to:

```text
outputs/plots/
outputs/models/
outputs/reports/
```

## Run Inference

Use the exported model to score bridge records:

```bash
python inference.py \
  --input "/path/to/DS3_infrastructure_bridges_5000.csv" \
  --output outputs/reports/sample_bridge_predictions.csv
```

The output CSV adds:

- `is_high_risk_pred`
- `risk_probability`
- `risk_tier`

Risk tiers:

| Tier | Rule |
|---|---|
| CRITICAL | `risk_probability >= 0.70` |
| ELEVATED | `0.35 <= risk_probability < 0.70` |
| NORMAL | `risk_probability < 0.35` |

## Results

Best model: **XGBoost**

Holdout metrics:

| Model | Accuracy | ROC-AUC | F1 | Average Precision |
|---|---:|---:|---:|---:|
| XGBoost | 0.9720 | 0.9942 | 0.8333 | 0.9402 |
| RandomForest | 0.9670 | 0.9936 | 0.8156 | 0.9287 |

Cross-validation metrics:

| Model | ROC-AUC | F1 | Average Precision |
|---|---:|---:|---:|
| XGBoost | 0.9900 +/- 0.0040 | 0.8275 +/- 0.0270 | 0.9164 +/- 0.0254 |
| RandomForest | 0.9878 +/- 0.0042 | 0.7904 +/- 0.0437 | 0.8961 +/- 0.0279 |

Inference verification on 5,000 bridge records:

| Risk Tier | Count |
|---|---:|
| CRITICAL | 398 |
| ELEVATED | 25 |
| NORMAL | 4,577 |

## Key Visuals

### Bridge Dataset Overview

![Bridge overview](outputs/plots/eda_01_bridge_overview.png)

### Cross-Validation Comparison

![Cross-validation comparison](outputs/plots/model_01_cv_comparison.png)

### Confusion Matrices

![Confusion matrices](outputs/plots/eval_01_confusion_matrices.png)

### ROC Curves

![ROC curves](outputs/plots/eval_02_roc_curves.png)

### Precision-Recall Curves

![Precision-Recall curves](outputs/plots/eval_03_pr_curves.png)

### Feature Importance

![Feature importance](outputs/plots/eval_04_feature_importance.png)

## Report

The generated project report is available at:

```text
outputs/reports/MatRisk_AI_Project_Report.pdf
```

It includes the aim, objectives, methodology, model results, inference output, conclusion, and selected visuals.

## Scope Note

The full MatRisk AI brief describes a larger 15-day system including CGNN, PINN, GAN inverse design, commodity backtesting, survival/RUL modelling, insurance analytics, SHAP/PDP explainability, Streamlit dashboard, simulator, DVC, MLflow, Docker, and GitHub transfer.

This repository contains the implemented and verified tabular ML baseline available in the supplied project files. The advanced modules above are future extensions unless added separately.
